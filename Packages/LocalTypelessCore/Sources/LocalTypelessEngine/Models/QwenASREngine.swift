// SPDX-License-Identifier: Apache-2.0
//
// Clean-room Swift runtime for Qwen3-ASR-1.7B on Core ML + Core AI (ANE),
// following the Apache-2.0 specification in `luokelabs/qwen3-asr-ane` (`asr_ane.py`).

import Foundation
import LocalTypelessIPC

#if canImport(Darwin)
import Darwin
#endif

#if canImport(CoreML)
import CoreML
#endif

/// Errors thrown by `QwenASREngine`.
public enum QwenASRError: Error, LocalizedError, Sendable {
    case notLoaded
    case runtimeUnavailable
    case missingArtifact(String)
    case encoderOutputInvalid(String)
    case bufferLayoutMismatch(String)
    case invalidAudio

    public var errorDescription: String? {
        switch self {
        case .notLoaded:
            return "Qwen3-ASR-1.7B engine is not loaded."
        case .runtimeUnavailable:
            return "CoreML / CoreAI / IOSurface frameworks are unavailable on this platform."
        case .missingArtifact(let path):
            return "Missing ASR model file: \(path)."
        case .encoderOutputInvalid(let detail):
            return "Invalid audio encoder output: \(detail)."
        case .bufferLayoutMismatch(let detail):
            return "ASR tensor layout mismatch: \(detail)."
        case .invalidAudio:
            return "Audio buffer contains no usable speech frames."
        }
    }
}

/// Result returned by a single Qwen3-ASR transcription pass.
public struct ASRTranscriptionResult: Sendable, Equatable {
    public let rawText: String
    public let detectedLanguage: String
    public let tokenIDs: [Int]
    /// Full decoder output sequence including any auto-language `<asr_text>` prefix for exact draft reuse.
    public let fullTokenIDs: [Int]
    /// Unfiltered decoder output token IDs captured before splitting or trimming.
    public let rawOutputTokenIDs: [Int]
    public let alternatives: [[WordAlternative]]
    public let encoderMs: Int
    public let decoderMs: Int
    public let totalMs: Int
    public let encoderCacheHits: Int
    public let reusedPromptRows: Int
    public let decoderCalls: Int
    public let hadNonFiniteLogits: Bool

    public init(
        rawText: String,
        detectedLanguage: String,
        tokenIDs: [Int],
        fullTokenIDs: [Int]? = nil,
        alternatives: [[WordAlternative]],
        encoderMs: Int = 0,
        totalMs: Int,
        encoderCacheHits: Int,
        reusedPromptRows: Int,
        decoderCalls: Int,
        rawOutputTokenIDs: [Int] = [],
        hadNonFiniteLogits: Bool = false,
        decoderMs: Int = 0
    ) {
        self.rawText = rawText
        self.detectedLanguage = detectedLanguage
        self.tokenIDs = tokenIDs
        self.fullTokenIDs = fullTokenIDs ?? tokenIDs
        self.rawOutputTokenIDs = rawOutputTokenIDs
        self.alternatives = alternatives
        self.encoderMs = encoderMs
        self.decoderMs = decoderMs
        self.totalMs = totalMs
        self.encoderCacheHits = encoderCacheHits
        self.reusedPromptRows = reusedPromptRows
        self.decoderCalls = decoderCalls
        self.hadNonFiniteLogits = hadNonFiniteLogits
    }
}

/// Candidate token and probability returned by shard-aware top-K softmax inspection.
public struct ASRTokenCandidate: Sendable, Equatable {
    public let tokenID: Int
    public let probability: Float

    public init(tokenID: Int, probability: Float) {
        self.tokenID = tokenID
        self.probability = probability
    }
}

/// Result of inspecting a single logit row across shards with NaN/Inf protection.
public struct ASRLogitInspection: Sendable, Equatable {
    public let argmaxID: Int?
    public let confidence: Float
    public let alternatives: [ASRTokenCandidate]
    public let hadNonFinite: Bool
    public let nonFiniteCount: Int
    public let minFinite: Float?
    public let maxFinite: Float?

    public init(
        argmaxID: Int?,
        confidence: Float,
        alternatives: [ASRTokenCandidate],
        hadNonFinite: Bool,
        nonFiniteCount: Int,
        minFinite: Float?,
        maxFinite: Float?
    ) {
        self.argmaxID = argmaxID
        self.confidence = confidence
        self.alternatives = alternatives
        self.hadNonFinite = hadNonFinite
        self.nonFiniteCount = nonFiniteCount
        self.minFinite = minFinite
        self.maxFinite = maxFinite
    }
}

/// Clean-room Qwen3-ASR-1.7B engine (`e17m.mlmodelc` + `cai_q4m/chunk0..3.aimodel` + `head.aimodel`).
///
/// Must be accessed sequentially (serialized via `VoicePipeline`'s dedicated ANE actor).
public final class QwenASREngine {
    // MARK: - Model Constants (`luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE`)

    public static let sampleRate = 16_000
    public static let hiddenDim = 2048
    public static let numKVHeads = 8
    public static let numHeads = 16
    public static let headDim = 128
    public static let numChunks = 4
    public static let layersPerChunk = 7
    public static let kvCapacity = 512
    public static let stepWidth = 64
    public static let headParts = 4
    public static let vocabSize = 151_936
    public static let shardSize = 37_984
    public static let ropeTheta: Double = 1_000_000.0
    public static let maxSafeAudioSeconds: Double = 18.0
    public static let negMaskBits: UInt16 = Float16Codec.neg30000Bits

    // Special token IDs (verified from HF tokenizer_config.json / vocab.json)
    public static let endoftextID = 151_643
    public static let imStartID = 151_644
    public static let imEndID = 151_645
    public static let audioStartID = 151_669
    public static let audioEndID = 151_670
    public static let audioPadID = 151_676
    public static let asrTextID = 151_704
    public static let systemID = 8948
    public static let userID = 872
    public static let assistantID = 77_091
    public static let newlineID = 198
    public static let eosTokenIDs: Set<Int> = [endoftextID, imEndID]

    // Alternative token defaults
    public static let defaultTopK = 5
    public static let defaultMinAltProb: Float = 0.025
    public static let defaultConfidenceThreshold: Float = 0.9

    // Precomputed RoPE inverse frequencies for HD = 128.
    private static let ropeInvFreqs: [Double] = {
        let half = headDim / 2
        return (0..<half).map { j in
            pow(ropeTheta, -Double(2 * j) / Double(headDim))
        }
    }()

    // MARK: - Pure Static Helpers (Unit-Testable Without Weights)

    /// Builds non-interleaved (half-split) RoPE cosine and sine fp16 bit tables of shape `[count, headDim]`.
    public static func buildRoPETables(
        start: Int,
        count: Int = stepWidth,
        headDim: Int = headDim,
        theta: Double = ropeTheta
    ) -> (cosBits: [UInt16], sinBits: [UInt16]) {
        let half = headDim / 2
        let inv: [Double]
        if headDim == Self.headDim && theta == Self.ropeTheta {
            inv = Self.ropeInvFreqs
        } else {
            inv = (0..<half).map { j in pow(theta, -Double(2 * j) / Double(headDim)) }
        }

        var cosBits = [UInt16](repeating: 0, count: count * headDim)
        var sinBits = [UInt16](repeating: 0, count: count * headDim)
        for t in 0..<count {
            let pos = Double(start + t)
            let rowBase = t * headDim
            for j in 0..<half {
                let angle = pos * inv[j]
                let c = Float16Codec.encode(Float(cos(angle)))
                let s = Float16Codec.encode(Float(sin(angle)))
                cosBits[rowBase + j] = c
                cosBits[rowBase + j + half] = c
                sinBits[rowBase + j] = s
                sinBits[rowBase + j + half] = s
            }
        }
        return (cosBits, sinBits)
    }

    /// Builds additive causal attention mask `[blockSize, capacity + blockSize]` (`0` = attend, `-30000` = mask).
    public static func buildCausalMask(
        start: Int,
        blockSize: Int = stepWidth,
        capacity: Int = kvCapacity,
        negBits: UInt16 = negMaskBits
    ) -> [UInt16] {
        let cols = capacity + blockSize
        var mask = [UInt16](repeating: negBits, count: blockSize * cols)
        let validHistory = min(max(0, start), capacity)
        for t in 0..<blockSize {
            let rowBase = t * cols
            if validHistory > 0 {
                for c in 0..<validHistory {
                    mask[rowBase + c] = 0
                }
            }
            for i in 0...t {
                mask[rowBase + capacity + i] = 0
            }
        }
        return mask
    }

    /// Builds Qwen3-ASR prompt head and tail token arrays around the audio embedding rows.
    public static func buildPromptParts(
        contextTokens: [Int] = [],
        forcedLanguageTokens: [Int]? = nil
    ) -> (head: [Int], tail: [Int]) {
        var head: [Int] = [imStartID, systemID, newlineID]
        if !contextTokens.isEmpty {
            head.append(contentsOf: contextTokens)
        }
        head.append(contentsOf: [imEndID, newlineID, imStartID, userID, newlineID, audioStartID])

        var tail: [Int] = [audioEndID, imEndID, newlineID, imStartID, assistantID, newlineID]
        if let forced = forcedLanguageTokens, !forced.isEmpty {
            tail.append(contentsOf: forced)
        }
        return (head, tail)
    }

    /// Splits auto-language decoder output at the first `<asr_text>` token (`151704`).
    public static func splitAutoLanguageTokens(
        _ tokens: [Int],
        asrTextTokenID: Int = asrTextID
    ) -> (languageTokens: [Int], transcriptTokens: [Int]) {
        guard let splitIdx = tokens.firstIndex(of: asrTextTokenID) else {
            return ([], tokens)
        }
        let lang = Array(tokens[..<splitIdx])
        let transcript = Array(tokens[(splitIdx + 1)...])
        return (lang, transcript)
    }

    /// Extracts clean language name from decoded prefix text (e.g. `"language Chinese"` -> `"Chinese"`, `"language None"` -> `""`).
    public static func parseLanguageLabel(_ rawLanguageHeader: String) -> String {
        var trimmed = rawLanguageHeader.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.lowercased().hasPrefix("language") {
            trimmed = String(trimmed.dropFirst("language".count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if trimmed.caseInsensitiveCompare("None") == .orderedSame {
            return ""
        }
        return trimmed
    }

    /// Parses full decoded auto-language text of the form `"language Chinese<asr_text>你好"`.
    public static func parseLanguageAndTranscript(
        decodedText: String,
        forcedLanguage: String? = nil
    ) -> (language: String, transcript: String) {
        if let forced = forcedLanguage?.trimmingCharacters(in: .whitespacesAndNewlines),
           !forced.isEmpty,
           forced.caseInsensitiveCompare("auto") != .orderedSame {
            return (forced, decodedText.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        let marker = "<asr_text>"
        guard let range = decodedText.range(of: marker) else {
            return ("", decodedText.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        let langRaw = String(decodedText[..<range.lowerBound])
        let textRaw = String(decodedText[range.upperBound...])
        return (
            parseLanguageLabel(langRaw),
            textRaw.trimmingCharacters(in: .whitespacesAndNewlines)
        )
    }

    /// Computes silence-gated generation budget preventing hallucination loops and KV overflow.
    public static func tokenBudget(
        maxTokens: Int = 512,
        audioSeconds: Double,
        promptLength: Int,
        capacity: Int = kvCapacity,
        stepWidth: Int = stepWidth
    ) -> Int {
        let safeAudioSeconds = max(0, audioSeconds)
        let durationCap = 24 + Int(safeAudioSeconds * 10.0)
        let kvCap = max(0, capacity - promptLength - stepWidth)
        return max(0, min(maxTokens, durationCap, kvCap))
    }

    /// Returns the number of leading identical prompt embedding rows reusable from the previous streaming call.
    ///
    /// Always caps at `min(previousRows, currentRows - 1)` so at least one row runs to refresh `yLast`.
    public static func prefixReuseStart(
        previous: [UInt16],
        previousRows: Int,
        current: [UInt16],
        currentRows: Int,
        rowWidth: Int = hiddenDim
    ) -> Int {
        guard previousRows > 0, currentRows > 1, rowWidth > 0 else { return 0 }
        guard previous.count >= previousRows * rowWidth, current.count >= currentRows * rowWidth else {
            return 0
        }
        let limit = min(previousRows, currentRows - 1)
        let rowBytes = rowWidth * MemoryLayout<UInt16>.stride
        return previous.withUnsafeBufferPointer { prevBuf in
            current.withUnsafeBufferPointer { currBuf in
                guard let prevBase = prevBuf.baseAddress, let currBase = currBuf.baseAddress else {
                    return 0
                }
                for row in 0..<limit {
                    let offset = row * rowWidth
                    if memcmp(prevBase.advanced(by: offset), currBase.advanced(by: offset), rowBytes) != 0 {
                        return row
                    }
                }
                return limit
            }
        }
    }

    /// Formats custom hotwords/terms into the system context line, capped to avoid exhausting the 512-row KV cache.
    public static func formatHotwordContext(_ hotwords: [String], maxCharacters: Int = 240) -> String {
        let cleaned = hotwords
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !cleaned.isEmpty else { return "" }
        var result = ""
        for word in cleaned {
            let candidate = result.isEmpty ? word : "\(result), \(word)"
            if candidate.count > maxCharacters {
                break
            }
            result = candidate
        }
        return result
    }

    /// Inspects sharded logit rows with finite-value guards and optional top-K softmax alternatives.
    public static func inspectShards(
        shards: [[Float]],
        shardSize: Int = shardSize,
        computeTopK: Bool = true,
        topK: Int = defaultTopK,
        minProb: Float = defaultMinAltProb,
        confidenceThreshold: Float = defaultConfidenceThreshold
    ) -> ASRLogitInspection {
        guard !shards.isEmpty, (!computeTopK || topK > 0) else {
            return ASRLogitInspection(
                argmaxID: nil,
                confidence: 0,
                alternatives: [],
                hadNonFinite: false,
                nonFiniteCount: 0,
                minFinite: nil,
                maxFinite: nil
            )
        }
        var shardMax = [Float](repeating: -.greatestFiniteMagnitude, count: shards.count)
        var top: [(id: Int, logit: Float)] = []
        if computeTopK {
            top.reserveCapacity(topK + 1)
        }

        var foundFinite = false
        var nonFiniteCount = 0
        var minFinite: Float = .greatestFiniteMagnitude
        var maxFinite: Float = -.greatestFiniteMagnitude
        var bestID = 0
        var bestVal: Float = -.greatestFiniteMagnitude

        for (s, values) in shards.enumerated() {
            let baseID = s * shardSize
            var localMax: Float = -.greatestFiniteMagnitude
            for (v, logit) in values.enumerated() {
                guard logit.isFinite else {
                    nonFiniteCount += 1
                    continue
                }
                foundFinite = true
                if logit < minFinite { minFinite = logit }
                if logit > maxFinite { maxFinite = logit }
                if logit > localMax { localMax = logit }
                if logit > bestVal {
                    bestVal = logit
                    bestID = baseID + v
                }
                if computeTopK {
                    insertTopK(&top, id: baseID + v, logit: logit, maxCount: topK)
                }
            }
            shardMax[s] = localMax
        }

        guard foundFinite else {
            return ASRLogitInspection(
                argmaxID: nil,
                confidence: 0,
                alternatives: [],
                hadNonFinite: nonFiniteCount > 0,
                nonFiniteCount: nonFiniteCount,
                minFinite: nil,
                maxFinite: nil
            )
        }

        guard computeTopK else {
            return ASRLogitInspection(
                argmaxID: bestID,
                confidence: 0,
                alternatives: [],
                hadNonFinite: nonFiniteCount > 0,
                nonFiniteCount: nonFiniteCount,
                minFinite: minFinite,
                maxFinite: maxFinite
            )
        }

        guard let best = top.first else {
            return ASRLogitInspection(
                argmaxID: nil,
                confidence: 0,
                alternatives: [],
                hadNonFinite: nonFiniteCount > 0,
                nonFiniteCount: nonFiniteCount,
                minFinite: minFinite,
                maxFinite: maxFinite
            )
        }
        let globalMax = best.logit
        let cutoff = globalMax - 12.0
        var sumExp: Double = 0
        for (s, values) in shards.enumerated() where shardMax[s] >= cutoff {
            for logit in values where logit.isFinite && logit >= cutoff {
                sumExp += exp(Double(logit - globalMax))
            }
        }
        let safeSum = max(sumExp, 1e-12)
        let bestProb = Float(1.0 / safeSum)
        if bestProb >= confidenceThreshold {
            return ASRLogitInspection(
                argmaxID: best.id,
                confidence: bestProb,
                alternatives: [],
                hadNonFinite: nonFiniteCount > 0,
                nonFiniteCount: nonFiniteCount,
                minFinite: minFinite,
                maxFinite: maxFinite
            )
        }
        let candidates = top.compactMap { entry -> ASRTokenCandidate? in
            let p = Float(exp(Double(entry.logit - globalMax)) / safeSum)
            guard p >= minProb else { return nil }
            return ASRTokenCandidate(tokenID: entry.id, probability: p)
        }
        return ASRLogitInspection(
            argmaxID: best.id,
            confidence: bestProb,
            alternatives: candidates,
            hadNonFinite: nonFiniteCount > 0,
            nonFiniteCount: nonFiniteCount,
            minFinite: minFinite,
            maxFinite: maxFinite
        )
    }

    /// Computes argmax and optional top-K softmax alternatives from sharded logit rows.
    public static func topKFromShards(
        shards: [[Float]],
        shardSize: Int = shardSize,
        topK: Int = defaultTopK,
        minProb: Float = defaultMinAltProb,
        confidenceThreshold: Float = defaultConfidenceThreshold
    ) -> (argmaxID: Int, confidence: Float, alternatives: [ASRTokenCandidate]) {
        guard !shards.isEmpty, topK > 0 else {
            return (0, 0, [])
        }
        let result = inspectShards(
            shards: shards,
            shardSize: shardSize,
            computeTopK: true,
            topK: topK,
            minProb: minProb,
            confidenceThreshold: confidenceThreshold
        )
        return (result.argmaxID ?? Self.endoftextID, result.confidence, result.alternatives)
    }

    private static func insertTopK(
        _ top: inout [(id: Int, logit: Float)],
        id: Int,
        logit: Float,
        maxCount: Int
    ) {
        guard logit.isFinite else { return }
        if top.count == maxCount, let tail = top.last, logit <= tail.logit {
            return
        }
        var idx = top.count
        top.append((id: id, logit: logit))
        while idx > 0 && top[idx].logit > top[idx - 1].logit {
            top.swapAt(idx, idx - 1)
            idx -= 1
        }
        if top.count > maxCount {
            top.removeLast()
        }
    }

    // MARK: - Runtime State

    private let melExtractor = MelSpectrogram()
    private var tokenizer: QwenBPETokenizer?
    private var embedMatrix: MmapMatrix?

    #if canImport(CoreML) && canImport(CoreAI) && canImport(IOSurface)
    private var encoderModel: MLModel?
    private var chunkSessions: [CoreAISession] = []
    private var headSession: CoreAISession?

    // Shared decoder p64 inputs & outputs
    private var decX: IOSurfaceBuffer?
    private var decCos: IOSurfaceBuffer?
    private var decSin: IOSurfaceBuffer?
    private var decMask: IOSurfaceBuffer?
    private var decCosTargets: [IOSurfaceBuffer] = []
    private var decSinTargets: [IOSurfaceBuffer] = []
    private var decMaskTargets: [IOSurfaceBuffer] = []
    private var chunkOutputsY: [IOSurfaceBuffer] = []
    private var chunkToNextCopy: [IOSurfaceBuffer?] = []
    private var needsCopyChunk3ToHeadV64 = false
    private var headV64X: IOSurfaceBuffer?
    private var headV64Logits: [IOSurfaceBuffer] = []

    // Single-token head v1 buffers
    private var headV1X: IOSurfaceBuffer?
    private var headV1Logits: [IOSurfaceBuffer] = []

    // Host-owned KV cache: [chunk][0=k, 1=v][layer]
    private var kvHist: [[[IOSurfaceBuffer]]] = []
    private var kvNew: [[[IOSurfaceBuffer]]] = []

    // Pre-validated CoreAI bindings
    private var chunkBindings: [CoreAIBinding] = []
    private var headV64Binding: CoreAIBinding?
    private var headV1Binding: CoreAIBinding?
    #endif

    // Streaming caches
    private var encoderCache: [Int: (melBits: [UInt16], embBits: [UInt16], validTokens: Int)] = [:]
    private var prevPromptEmb: [UInt16] = []
    private var prevPromptRows = 0
    private var loadedDirectory: URL?

    public var isLoaded: Bool {
        #if canImport(CoreML) && canImport(CoreAI) && canImport(IOSurface)
        return encoderModel != nil && headSession != nil && chunkSessions.count == Self.numChunks && embedMatrix != nil && tokenizer != nil
        #else
        return false
        #endif
    }

    public init() {}

    deinit {
        unload()
    }

    /// Clears streaming encoder and prompt-prefix caches (call when starting a fresh utterance).
    public func resetStreamingCaches() {
        encoderCache.removeAll(keepingCapacity: false)
        clearPromptPrefixCache()
    }

    internal var cachedPromptRowCount: Int {
        prevPromptRows
    }

    internal func commitPromptPrefix(embeddings: [UInt16], rows: Int) {
        prevPromptEmb = embeddings
        prevPromptRows = rows
    }

    internal func clearPromptPrefixCache() {
        prevPromptEmb.removeAll(keepingCapacity: false)
        prevPromptRows = 0
    }

    /// Loads `e17m.mlmodelc`, `cai_q4m/chunk0..3.aimodel` (`p64` only), `head.aimodel` (`v1`, `v64`),
    /// `embed.f16` (mmap), and the tokenizer sequentially to keep first-compile memory peak low.
    public func load(
        modelDirectory: URL,
        onStatus: (@Sendable (String) -> Void)? = nil
    ) async throws {
        #if canImport(CoreML) && canImport(CoreAI) && canImport(IOSurface)
        if isLoaded && loadedDirectory == modelDirectory {
            return
        }
        unload()
        ANEEnvironment.configureBondedCompileMode()
        let loadStart = CFAbsoluteTimeGetCurrent()
        DiagnosticsLog.shared.info("asr", "Loading Qwen3-ASR from \(modelDirectory.lastPathComponent)…")

        do {
            let fm = FileManager.default
            let encoderURL = modelDirectory.appendingPathComponent("e17m.mlmodelc", isDirectory: true)
            let caiDir = modelDirectory.appendingPathComponent("cai_q4m", isDirectory: true)
            let embedURL = modelDirectory.appendingPathComponent("embed.f16")
            let headURL = caiDir.appendingPathComponent("head.aimodel", isDirectory: true)

            for required in [encoderURL, headURL, embedURL] {
                guard fm.fileExists(atPath: required.path) else {
                    throw QwenASRError.missingArtifact(required.path)
                }
            }
            for c in 0..<Self.numChunks {
                let chunkURL = caiDir.appendingPathComponent("chunk\(c).aimodel", isDirectory: true)
                guard fm.fileExists(atPath: chunkURL.path) else {
                    throw QwenASRError.missingArtifact(chunkURL.path)
                }
            }

            onStatus?("Loading ASR tokenizer & embeddings…")
            let tTok0 = CFAbsoluteTimeGetCurrent()
            let tok = try QwenBPETokenizer(modelDirectory: modelDirectory)
            let emb = try MmapMatrix.openRawFloat16(
                at: embedURL,
                columns: Self.hiddenDim,
                expectedRows: Self.vocabSize
            )
            let tokMs = Int(((CFAbsoluteTimeGetCurrent() - tTok0) * 1000.0).rounded())
            DiagnosticsLog.shared.info("asr", "Loaded tokenizer & embeddings in \(tokMs) ms.")

            onStatus?("Loading ASR audio encoder…")
            let tEnc0 = CFAbsoluteTimeGetCurrent()
            let mlConfig = MLModelConfiguration()
            mlConfig.computeUnits = .cpuAndNeuralEngine
            let encModel = try MLModel(contentsOf: encoderURL, configuration: mlConfig)
            let encLoadMs = Int(((CFAbsoluteTimeGetCurrent() - tEnc0) * 1000.0).rounded())
            DiagnosticsLog.shared.info("asr", "Loaded e17m.mlmodelc in \(encLoadMs) ms.")

            // Load chunks sequentially (1 at a time) to avoid spiking compilation memory.
            var sessions: [CoreAISession] = []
            sessions.reserveCapacity(Self.numChunks)
            let tDecLoad0 = CFAbsoluteTimeGetCurrent()
            for c in 0..<Self.numChunks {
                onStatus?("Compiling ASR decoder \(c + 1)/\(Self.numChunks)…")
                let chunkURL = caiDir.appendingPathComponent("chunk\(c).aimodel", isDirectory: true)
                let session = try await CoreAISession.loadModel(
                    at: chunkURL,
                    functions: ["p64"],
                    compute: .neuralEngine,
                    clearCacheOnRetry: true
                )
                sessions.append(session)
            }

            onStatus?("Compiling ASR LM head…")
            let headSess = try await CoreAISession.loadModel(
                at: headURL,
                functions: ["v1", "v64"],
                compute: .neuralEngine,
                clearCacheOnRetry: true
            )
            let decLoadMs = Int(((CFAbsoluteTimeGetCurrent() - tDecLoad0) * 1000.0).rounded())
            DiagnosticsLog.shared.info("asr", "Compiled 4 decoder chunks + head in \(decLoadMs) ms.")

            let chunkFns = try sessions.map { try $0.function(named: "p64") }
            let headV64Fn = try headSess.function(named: "v64")
            let headV1Fn = try headSess.function(named: "v1")

            // Allocate shared p64 input buffers from chunk 0 descriptors (splitting if another chunk differs in strides).
            let xBuf = try chunkFns[0].makeInputBuffer(named: "x")
            let cosBuf = try chunkFns[0].makeInputBuffer(named: "cos")
            let sinBuf = try chunkFns[0].makeInputBuffer(named: "sin")
            let maskBuf = try chunkFns[0].makeInputBuffer(named: "mask")
            var cosTargets: [IOSurfaceBuffer] = [cosBuf]
            var sinTargets: [IOSurfaceBuffer] = [sinBuf]
            var maskTargets: [IOSurfaceBuffer] = [maskBuf]

            func resolveSharedInput(
                name: String,
                for chunkIndex: Int,
                targets: inout [IOSurfaceBuffer]
            ) throws -> IOSurfaceBuffer {
                guard let spec = chunkFns[chunkIndex].inputs[name] else {
                    throw QwenASRError.bufferLayoutMismatch("Missing chunk\(chunkIndex) input '\(name)' descriptor.")
                }
                if let existing = targets.first(where: { $0.matchesLayout(of: spec) }) {
                    return existing
                }
                let primary = targets[0]
                DiagnosticsLog.shared.warning(
                    "asr",
                    "chunk\(chunkIndex) '\(name)' layout differs from chunk0 — expects scalar=\(spec.scalarType.rawValue) shape=\(spec.shape) strides=\(spec.preferredStrides), primary scalar=\(primary.scalarType.rawValue) shape=\(primary.shape) strides=\(primary.strides); allocating separate buffer."
                )
                let dedicated = try chunkFns[chunkIndex].makeInputBuffer(named: name)
                targets.append(dedicated)
                return dedicated
            }

            // Allocate zero-copy chained intermediate Y buffers between chunks (copying if preferredStrides differ).
            var yBuffers: [IOSurfaceBuffer] = []
            var copyTargets = [IOSurfaceBuffer?](repeating: nil, count: Self.numChunks)
            yBuffers.reserveCapacity(Self.numChunks)
            for c in 0..<(Self.numChunks - 1) {
                guard let outSpec = chunkFns[c].outputs["y"],
                      let inSpec = chunkFns[c + 1].inputs["x"] else {
                    throw QwenASRError.bufferLayoutMismatch("Missing chunk\(c) 'y' or chunk\(c + 1) 'x' descriptor.")
                }
                let nextInput = try chunkFns[c + 1].makeInputBuffer(named: "x")
                if !nextInput.matchesLayout(of: outSpec) {
                    DiagnosticsLog.shared.warning(
                        "asr",
                        "chunk\(c).y -> chunk\(c + 1).x layout mismatch — out=(\(outSpec.scalarType.rawValue), \(outSpec.shape), \(outSpec.preferredStrides)) in=(\(inSpec.scalarType.rawValue), \(inSpec.shape), \(inSpec.preferredStrides)); allocating separate surface and copying."
                    )
                    let outBuf = try chunkFns[c].makeOutputBuffer(named: "y")
                    yBuffers.append(outBuf)
                    copyTargets[c] = nextInput
                } else {
                    yBuffers.append(nextInput)
                }
            }
            guard let chunk3YSpec = chunkFns[Self.numChunks - 1].outputs["y"],
                  let headV64XSpec = headV64Fn.inputs["x"] else {
                throw QwenASRError.bufferLayoutMismatch("Missing chunk3 'y' or head.v64 'x' descriptor.")
            }
            let hV64X = try headV64Fn.makeInputBuffer(named: "x")
            let copyChunk3ToHead = !hV64X.matchesLayout(of: chunk3YSpec)
            let chunk3Y: IOSurfaceBuffer
            if copyChunk3ToHead {
                DiagnosticsLog.shared.warning(
                    "asr",
                    "chunk3.y -> head.v64.x layout mismatch — out=(\(chunk3YSpec.scalarType.rawValue), \(chunk3YSpec.shape), \(chunk3YSpec.preferredStrides)) in=(\(headV64XSpec.scalarType.rawValue), \(headV64XSpec.shape), \(headV64XSpec.preferredStrides)); allocating separate surface and copying."
                )
                chunk3Y = try chunkFns[Self.numChunks - 1].makeOutputBuffer(named: "y")
            } else {
                chunk3Y = hV64X
            }
            yBuffers.append(chunk3Y)

            // Allocate host-owned KV caches and per-call KV output buffers.
            var hist: [[[IOSurfaceBuffer]]] = []
            var news: [[[IOSurfaceBuffer]]] = []
            hist.reserveCapacity(Self.numChunks)
            news.reserveCapacity(Self.numChunks)

            var bindings: [CoreAIBinding] = []
            bindings.reserveCapacity(Self.numChunks)

            for c in 0..<Self.numChunks {
                let fn = chunkFns[c]
                let inX = c == 0 ? xBuf : (copyTargets[c - 1] ?? yBuffers[c - 1])
                let outY = yBuffers[c]
                let chunkCos = try resolveSharedInput(name: "cos", for: c, targets: &cosTargets)
                let chunkSin = try resolveSharedInput(name: "sin", for: c, targets: &sinTargets)
                let chunkMask = try resolveSharedInput(name: "mask", for: c, targets: &maskTargets)

                var ins: [String: IOSurfaceBuffer] = [
                    "x": inX,
                    "cos": chunkCos,
                    "sin": chunkSin,
                    "mask": chunkMask
                ]
                var outs: [String: IOSurfaceBuffer] = ["y": outY]

                var cHist: [[IOSurfaceBuffer]] = [[], []]
                var cNew: [[IOSurfaceBuffer]] = [[], []]

                for (aIdx, prefix) in [(0, "k"), (1, "v")] {
                    for j in 0..<Self.layersPerChunk {
                        let hBuf = try fn.makeInputBuffer(named: "\(prefix)\(j)")
                        let nBuf = try fn.makeOutputBuffer(named: "\(prefix)n\(j)")
                        ins["\(prefix)\(j)"] = hBuf
                        outs["\(prefix)n\(j)"] = nBuf
                        cHist[aIdx].append(hBuf)
                        cNew[aIdx].append(nBuf)
                    }
                }
                hist.append(cHist)
                news.append(cNew)
                bindings.append(try fn.prepareBinding(inputs: ins, outputs: outs))
            }

            // Head v64 & v1 buffers + bindings.
            var v64Logits: [IOSurfaceBuffer] = []
            var v64Outs: [String: IOSurfaceBuffer] = [:]
            for p in 0..<Self.headParts {
                let buf = try headV64Fn.makeOutputBuffer(named: "l\(p)")
                v64Logits.append(buf)
                v64Outs["l\(p)"] = buf
            }
            let v64Bind = try headV64Fn.prepareBinding(inputs: ["x": hV64X], outputs: v64Outs)

            let hV1X = try headV1Fn.makeInputBuffer(named: "x")
            var v1Logits: [IOSurfaceBuffer] = []
            var v1Outs: [String: IOSurfaceBuffer] = [:]
            for p in 0..<Self.headParts {
                let buf = try headV1Fn.makeOutputBuffer(named: "l\(p)")
                v1Logits.append(buf)
                v1Outs["l\(p)"] = buf
            }
            let v1Bind = try headV1Fn.prepareBinding(inputs: ["x": hV1X], outputs: v1Outs)

            self.tokenizer = tok
            self.embedMatrix = emb
            self.encoderModel = encModel
            self.chunkSessions = sessions
            self.headSession = headSess
            self.decX = xBuf
            self.decCos = cosBuf
            self.decSin = sinBuf
            self.decMask = maskBuf
            self.decCosTargets = cosTargets
            self.decSinTargets = sinTargets
            self.decMaskTargets = maskTargets
            self.chunkOutputsY = yBuffers
            self.chunkToNextCopy = copyTargets
            self.needsCopyChunk3ToHeadV64 = copyChunk3ToHead
            self.headV64X = hV64X
            self.headV64Logits = v64Logits
            self.headV1X = hV1X
            self.headV1Logits = v1Logits
            self.kvHist = hist
            self.kvNew = news
            self.chunkBindings = bindings
            self.headV64Binding = v64Bind
            self.headV1Binding = v1Bind
            self.loadedDirectory = modelDirectory
            self.resetStreamingCaches()

            let totalLoadMs = Int(((CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0).rounded())
            DiagnosticsLog.shared.info("asr", "Qwen3-ASR ready in \(totalLoadMs) ms (copyChunk3=\(copyChunk3ToHead)).")
        } catch {
            let totalLoadMs = Int(((CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0).rounded())
            DiagnosticsLog.shared.error("asr", "Qwen3-ASR load failed after \(totalLoadMs) ms: \(error)")
            unload()
            throw error
        }
        #else
        _ = modelDirectory
        _ = onStatus
        throw QwenASRError.runtimeUnavailable
        #endif
    }

    /// Releases CoreML, CoreAI, IOSurface, mmap, and streaming cache memory immediately.
    public func unload() {
        #if canImport(CoreML) && canImport(CoreAI) && canImport(IOSurface)
        chunkBindings.removeAll()
        headV64Binding = nil
        headV1Binding = nil
        for s in chunkSessions { s.unload() }
        chunkSessions.removeAll()
        headSession?.unload()
        headSession = nil
        encoderModel = nil
        decX = nil
        decCos = nil
        decSin = nil
        decMask = nil
        decCosTargets.removeAll()
        decSinTargets.removeAll()
        decMaskTargets.removeAll()
        chunkOutputsY.removeAll()
        chunkToNextCopy.removeAll()
        needsCopyChunk3ToHeadV64 = false
        headV64X = nil
        headV64Logits.removeAll()
        headV1X = nil
        headV1Logits.removeAll()
        kvHist.removeAll()
        kvNew.removeAll()
        #endif

        embedMatrix?.close()
        embedMatrix = nil
        tokenizer = nil
        loadedDirectory = nil
        resetStreamingCaches()
    }

    /// Transcribes mono 16 kHz Float32 PCM audio with optional hotword context, forced language,
    /// streaming draft verification (up to 63 tokens/call), and top-K uncertain-word alternatives.
    public func transcribe(
        samples: [Float],
        language: String = "auto",
        hotwords: [String] = [],
        draft: String = "",
        draftTokenIDs: [Int] = [],
        maxTokens: Int = 512,
        includeAlternatives: Bool = true
    ) async throws -> ASRTranscriptionResult {
        #if canImport(CoreML) && canImport(CoreAI) && canImport(IOSurface)
        guard isLoaded,
              let tok = tokenizer,
              let emb = embedMatrix,
              let enc = encoderModel,
              let xBuf = decX,
              let lastY = chunkOutputsY.last,
              let hV1X = headV1X,
              let hV1Bind = headV1Binding,
              let hV64Bind = headV64Binding,
              let hV64X = headV64X,
              !decCosTargets.isEmpty,
              !decSinTargets.isEmpty,
              !decMaskTargets.isEmpty else {
            throw QwenASRError.notLoaded
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        // Clip safely to maxSafeAudioSeconds + small margin? Allow caller's samples up to KV limit check below.
        let windows = melExtractor.computeWindowed(samples: samples, windowFrames: MelSpectrogram.defaultWindowFrames)
        guard !windows.isEmpty else {
            DiagnosticsLog.shared.warning("asr", "No mel windows computed for \(samples.count) samples.")
            return ASRTranscriptionResult(
                rawText: "",
                detectedLanguage: "",
                tokenIDs: [],
                alternatives: [],
                encoderMs: 0,
                totalMs: 0,
                encoderCacheHits: 0,
                reusedPromptRows: 0,
                decoderCalls: 0
            )
        }

        // Encode 8 s windows with bit-identical window caching.
        var audioRowsBits: [UInt16] = []
        var totalAudioTokens = 0
        var encHits = 0
        for (windowIndex, win) in windows.enumerated() {
            let melBits = MelSpectrogram.samplesToFloat16(win.mel)
            if win.validFrames == MelSpectrogram.defaultWindowFrames,
               let cached = encoderCache[windowIndex],
               cached.melBits == melBits {
                audioRowsBits.append(contentsOf: cached.embBits)
                totalAudioTokens += cached.validTokens
                encHits += 1
                continue
            }

            let encoded = try runEncoderWindow(
                encoder: enc,
                melBits: melBits,
                validTokens: win.validTokens
            )
            audioRowsBits.append(contentsOf: encoded)
            totalAudioTokens += win.validTokens
            if win.validFrames == MelSpectrogram.defaultWindowFrames {
                encoderCache[windowIndex] = (melBits: melBits, embBits: encoded, validTokens: win.validTokens)
            }
        }
        let t1 = CFAbsoluteTimeGetCurrent()

        // Build prompt token embeddings, replacing <|audio_pad|> rows with encoder output rows.
        let trimmedLang = language.trimmingCharacters(in: .whitespacesAndNewlines)
        let isAutoLang = trimmedLang.isEmpty || trimmedLang.caseInsensitiveCompare("auto") == .orderedSame
        let contextStr = Self.formatHotwordContext(hotwords)
        let contextTokens = contextStr.isEmpty ? [] : tok.encode("\(contextStr)\n", parseAddedTokens: false)
        let forcedTokens: [Int]? = isAutoLang ? nil : (tok.encode("language \(trimmedLang)", parseAddedTokens: false) + [Self.asrTextID])
        let (headIDs, tailIDs) = Self.buildPromptParts(
            contextTokens: contextTokens,
            forcedLanguageTokens: forcedTokens
        )

        let maxAudioRowsFit = max(0, Self.kvCapacity - headIDs.count - tailIDs.count - Self.stepWidth - 16)
        let usableAudioTokens = min(totalAudioTokens, maxAudioRowsFit)
        guard usableAudioTokens > 0 else {
            throw QwenASRError.invalidAudio
        }

        let promptLen = headIDs.count + usableAudioTokens + tailIDs.count
        var promptEmb = [UInt16](repeating: 0, count: promptLen * Self.hiddenDim)
        try promptEmb.withUnsafeMutableBufferPointer { dst in
            guard let dstBase = dst.baseAddress else { return }
            try emb.copyRowsUInt16(indices: headIDs, into: dstBase)
            audioRowsBits.withUnsafeBufferPointer { audioPtr in
                guard let aBase = audioPtr.baseAddress else { return }
                memcpy(
                    dstBase.advanced(by: headIDs.count * Self.hiddenDim),
                    aBase,
                    usableAudioTokens * Self.hiddenDim * MemoryLayout<UInt16>.stride
                )
            }
            try emb.copyRowsUInt16(
                indices: tailIDs,
                into: dstBase.advanced(by: (headIDs.count + usableAudioTokens) * Self.hiddenDim)
            )
        }

        // Prefix KV reuse across live streaming calls of the same dictation.
        let reuseStart = Self.prefixReuseStart(
            previous: prevPromptEmb,
            previousRows: prevPromptRows,
            current: promptEmb,
            currentRows: promptLen,
            rowWidth: Self.hiddenDim
        )

        var calls = 0
        var lastCount = 0
        var pos = reuseStart
        var hadNonFiniteLogits = false
        var nonFiniteWarningCount = 0
        var firstEmittedToken = Self.endoftextID
        var outTokens: [Int] = []
        var tokenAltRecords: [[ASRTokenCandidate]] = []
        let tDec0 = CFAbsoluteTimeGetCurrent()
        let tDec1: CFAbsoluteTime

        func recordInspection(_ inspect: ASRLogitInspection, stage: String) -> Int? {
            if inspect.hadNonFinite {
                hadNonFiniteLogits = true
                if nonFiniteWarningCount < 3 || inspect.argmaxID == nil {
                    nonFiniteWarningCount += 1
                    let minStr = inspect.minFinite.map { String(format: "%.3f", $0) } ?? "nil"
                    let maxStr = inspect.maxFinite.map { String(format: "%.3f", $0) } ?? "nil"
                    DiagnosticsLog.shared.warning(
                        "asr",
                        "Non-finite logits at \(stage): count=\(inspect.nonFiniteCount) min=\(minStr) max=\(maxStr) allNonFinite=\(inspect.argmaxID == nil)"
                    )
                }
            }
            return inspect.argmaxID
        }

        do {
            // Prefill blocks of 64 starting from reuseStart.
            while pos < promptLen {
                let n = min(Self.stepWidth, promptLen - pos)
                try fillDecoderInputs(
                    xBuf: xBuf,
                    cosTargets: decCosTargets,
                    sinTargets: decSinTargets,
                    maskTargets: decMaskTargets,
                    embFlat: promptEmb,
                    rowOffset: pos,
                    rowCount: n,
                    startPosition: pos
                )
                for (cIdx, bind) in chunkBindings.enumerated() {
                    try await bind.run()
                    if let copyDst = chunkToNextCopy[cIdx] {
                        try copyChunkYToHeadV64(source: chunkOutputsY[cIdx], destination: copyDst, validRows: n)
                    }
                }
                copyKVNewToHistory(start: pos, count: n)
                lastCount = n
                calls += 1
                pos += n
            }

            // Only commit prefix cache AFTER all prefill chunks succeed and update kvHist.
            commitPromptPrefix(embeddings: promptEmb, rows: promptLen)

            // Run head.v1 on the final prefill hidden row (lastY[0, :, 0, lastCount - 1]).
            copyLastRowToHeadV1(source: lastY, rowIndex: lastCount - 1, destination: hV1X)
            try await hV1Bind.run()

            let audioSeconds = Double(samples.count) / Double(Self.sampleRate)
            let limit = Self.tokenBudget(
                maxTokens: maxTokens,
                audioSeconds: audioSeconds,
                promptLength: promptLen
            )

            // Inspect first emitted token.
            var firstInspect = inspectLogits(
                shards: headV1Logits,
                timeIndex: 0,
                computeTopK: includeAlternatives
            )
            var nxt = recordInspection(firstInspect, stage: "head.v1") ?? Self.endoftextID
            firstEmittedToken = nxt

            let draftTokens: [Int]
            if !draftTokenIDs.isEmpty {
                draftTokens = draftTokenIDs
            } else if !draft.isEmpty {
                draftTokens = tok.encode(draft, parseAddedTokens: false)
            } else {
                draftTokens = []
            }
            var stillMatchingDraft = !draftTokens.isEmpty

            while !Self.eosTokenIDs.contains(nxt) && outTokens.count < limit {
                outTokens.append(nxt)
                tokenAltRecords.append(firstInspect.alternatives)
                let k = outTokens.count
                let startPos = promptLen + k - 1
                if startPos >= Self.kvCapacity {
                    break
                }

                stillMatchingDraft = stillMatchingDraft && k <= draftTokens.count && draftTokens[k - 1] == nxt
                let propEnd = min(draftTokens.count, k + Self.stepWidth - 1, limit)
                let prop: [Int] = (stillMatchingDraft && propEnd > k) ? Array(draftTokens[k..<propEnd]) : []

                let batchIDs = [nxt] + prop
                var batchEmb = [UInt16](repeating: 0, count: batchIDs.count * Self.hiddenDim)
                try batchEmb.withUnsafeMutableBufferPointer { dst in
                    guard let base = dst.baseAddress else { return }
                    try emb.copyRowsUInt16(indices: batchIDs, into: base)
                }

                try fillDecoderInputs(
                    xBuf: xBuf,
                    cosTargets: decCosTargets,
                    sinTargets: decSinTargets,
                    maskTargets: decMaskTargets,
                    embFlat: batchEmb,
                    rowOffset: 0,
                    rowCount: batchIDs.count,
                    startPosition: startPos
                )
                for (cIdx, bind) in chunkBindings.enumerated() {
                    try await bind.run()
                    if let copyDst = chunkToNextCopy[cIdx] {
                        try copyChunkYToHeadV64(source: chunkOutputsY[cIdx], destination: copyDst, validRows: batchIDs.count)
                    }
                }
                if needsCopyChunk3ToHeadV64 {
                    try copyChunkYToHeadV64(source: lastY, destination: hV64X, validRows: batchIDs.count)
                }
                try await hV64Bind.run()
                copyKVNewToHistory(start: startPos, count: batchIDs.count)
                calls += 1

                var acceptedIdx = 0
                firstInspect = inspectLogits(
                    shards: headV64Logits,
                    timeIndex: 0,
                    computeTopK: includeAlternatives
                )
                nxt = recordInspection(firstInspect, stage: "head.v64[0]") ?? Self.endoftextID

                while acceptedIdx < prop.count &&
                        nxt == prop[acceptedIdx] &&
                        !Self.eosTokenIDs.contains(nxt) &&
                        outTokens.count < limit {
                    outTokens.append(nxt)
                    tokenAltRecords.append(firstInspect.alternatives)
                    acceptedIdx += 1
                    firstInspect = inspectLogits(
                        shards: headV64Logits,
                        timeIndex: acceptedIdx,
                        computeTopK: includeAlternatives
                    )
                    nxt = recordInspection(firstInspect, stage: "head.v64[\(acceptedIdx)]") ?? Self.endoftextID
                }
                if !prop.isEmpty && acceptedIdx < prop.count {
                    stillMatchingDraft = false
                }
            }
            tDec1 = CFAbsoluteTimeGetCurrent()
        } catch {
            clearPromptPrefixCache()
            DiagnosticsLog.shared.error(
                "asr",
                "Decode failed (pos=\(pos)/\(promptLen), reuseStart=\(reuseStart), calls=\(calls)): \(error); cleared KV prefix cache."
            )
            throw error
        }

        // Split auto-language header from transcript tokens.
        let detectedLanguage: String
        let transcriptTokens: [Int]
        let transcriptAltRecords: [[ASRTokenCandidate]]
        if isAutoLang {
            if let splitIdx = outTokens.firstIndex(of: Self.asrTextID) {
                let langSlice = Array(outTokens[..<splitIdx])
                detectedLanguage = Self.parseLanguageLabel(tok.decode(langSlice, skipSpecialTokens: true))
                transcriptTokens = Array(outTokens[(splitIdx + 1)...])
                transcriptAltRecords = Array(tokenAltRecords[(splitIdx + 1)...])
            } else {
                detectedLanguage = ""
                transcriptTokens = outTokens
                transcriptAltRecords = tokenAltRecords
            }
        } else {
            detectedLanguage = trimmedLang
            transcriptTokens = outTokens
            transcriptAltRecords = tokenAltRecords
        }

        let transcript = tok.decode(transcriptTokens, skipSpecialTokens: true)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        // Build UI-ready uncertain word alternatives (only positions where runner-up >= minAltProb).
        var alternatives: [[WordAlternative]] = []
        if includeAlternatives {
            for candidates in transcriptAltRecords where candidates.count > 1 {
                let mapped = candidates.compactMap { cand -> WordAlternative? in
                    let rawPiece = tok.decode([cand.tokenID], skipSpecialTokens: true)
                    guard !rawPiece.isEmpty, !rawPiece.contains("\u{FFFD}") else { return nil }
                    return WordAlternative(token: rawPiece, probability: cand.probability)
                }
                if mapped.count > 1 {
                    alternatives.append(mapped)
                }
            }
        }

        let t2 = CFAbsoluteTimeGetCurrent()
        let encoderMs = Int(((t1 - t0) * 1000.0).rounded())
        let decoderMs = Int(((tDec1 - tDec0) * 1000.0).rounded())
        let totalMs = Int(((t2 - t0) * 1000.0).rounded())
        let tokenPreview = outTokens.prefix(16).map(String.init).joined(separator: ",")
        DiagnosticsLog.shared.info(
            "asr",
            "lang=\(detectedLanguage.isEmpty ? "none" : detectedLanguage) outTokens=\(outTokens.count) firstTok=\(firstEmittedToken) [\(tokenPreview)] rawChars=\(transcript.count) encMs=\(encoderMs) decMs=\(decoderMs) totalMs=\(totalMs) calls=\(calls) encHits=\(encHits) reused=\(reuseStart) nonFinite=\(hadNonFiniteLogits)"
        )
        return ASRTranscriptionResult(
            rawText: transcript,
            detectedLanguage: detectedLanguage,
            tokenIDs: transcriptTokens,
            fullTokenIDs: outTokens,
            alternatives: alternatives,
            encoderMs: encoderMs,
            totalMs: totalMs,
            encoderCacheHits: encHits,
            reusedPromptRows: reuseStart,
            decoderCalls: calls,
            rawOutputTokenIDs: outTokens,
            hadNonFiniteLogits: hadNonFiniteLogits,
            decoderMs: decoderMs
        )
        #else
        _ = samples
        _ = language
        _ = hotwords
        _ = draft
        _ = draftTokenIDs
        _ = maxTokens
        _ = includeAlternatives
        throw QwenASRError.runtimeUnavailable
        #endif
    }

    // MARK: - Private CoreML / CoreAI Buffer Operations

    #if canImport(CoreML) && canImport(CoreAI) && canImport(IOSurface)
    private func runEncoderWindow(
        encoder: MLModel,
        melBits: [UInt16],
        validTokens: Int
    ) throws -> [UInt16] {
        let melArr = try MLMultiArray(shape: [1, 128, 800], dataType: .float16)
        let melStrides = melArr.strides.map { $0.intValue }
        let melPtr = melArr.dataPointer.assumingMemoryBound(to: UInt16.self)
        let mS1 = melStrides[1]
        let mS2 = melStrides[2]
        for m in 0..<128 {
            let dstRow = m * mS1
            let srcRow = m * 800
            if mS2 == 1 {
                melBits.withUnsafeBufferPointer { src in
                    guard let base = src.baseAddress else { return }
                    memcpy(melPtr.advanced(by: dstRow), base.advanced(by: srcRow), 800 * MemoryLayout<UInt16>.stride)
                }
            } else {
                for f in 0..<800 {
                    melPtr[dstRow + f * mS2] = melBits[srcRow + f]
                }
            }
        }

        let kmArr = try MLMultiArray(shape: [1, 1, 1, 104], dataType: .float16)
        let kmStride = kmArr.strides[3].intValue
        let kmPtr = kmArr.dataPointer.assumingMemoryBound(to: UInt16.self)
        for i in 0..<104 {
            kmPtr[i * kmStride] = i < validTokens ? 0 : Self.negMaskBits
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "mel": MLFeatureValue(multiArray: melArr),
            "km": MLFeatureValue(multiArray: kmArr)
        ])
        let output = try encoder.prediction(from: provider)
        guard let embArr = output.featureValue(for: "emb")?.multiArrayValue else {
            throw QwenASRError.encoderOutputInvalid("Missing 'emb' MLMultiArray output.")
        }

        let eStrides = embArr.strides.map { $0.intValue }
        guard eStrides.count == 3 else {
            throw QwenASRError.encoderOutputInvalid("Unexpected 'emb' rank \(eStrides.count).")
        }
        let sTok = eStrides[1]
        let sDim = eStrides[2]
        let safeValid = min(validTokens, embArr.shape[1].intValue)
        var outBits = [UInt16](repeating: 0, count: safeValid * Self.hiddenDim)

        switch embArr.dataType {
        case .float16:
            let srcPtr = embArr.dataPointer.assumingMemoryBound(to: UInt16.self)
            outBits.withUnsafeMutableBufferPointer { dst in
                guard let dBase = dst.baseAddress else { return }
                for t in 0..<safeValid {
                    let sRow = t * sTok
                    let dRow = t * Self.hiddenDim
                    if sDim == 1 {
                        memcpy(dBase.advanced(by: dRow), srcPtr.advanced(by: sRow), Self.hiddenDim * MemoryLayout<UInt16>.stride)
                    } else {
                        for d in 0..<Self.hiddenDim {
                            dBase[dRow + d] = srcPtr[sRow + d * sDim]
                        }
                    }
                }
            }
        case .float32:
            let srcPtr = embArr.dataPointer.assumingMemoryBound(to: Float.self)
            for t in 0..<safeValid {
                let sRow = t * sTok
                let dRow = t * Self.hiddenDim
                for d in 0..<Self.hiddenDim {
                    outBits[dRow + d] = Float16Codec.encode(srcPtr[sRow + d * sDim])
                }
            }
        default:
            throw QwenASRError.encoderOutputInvalid("Unsupported 'emb' dtype \(embArr.dataType.rawValue).")
        }
        return outBits
    }

    private func fillDecoderInputs(
        xBuf: IOSurfaceBuffer,
        cosTargets: [IOSurfaceBuffer],
        sinTargets: [IOSurfaceBuffer],
        maskTargets: [IOSurfaceBuffer],
        embFlat: [UInt16],
        rowOffset: Int,
        rowCount n: Int,
        startPosition start: Int
    ) throws {
        guard n > 0, n <= Self.stepWidth else {
            throw QwenASRError.bufferLayoutMismatch("Invalid decoder row count \(n).")
        }

        // x: (1, D=2048, 1, T=64), valid rows 0..<n filled transposed from [n, D].
        let xSD = xBuf.strides[1]
        let xST = xBuf.strides[3]
        xBuf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            memset(base, 0, raw.count)
            let ptr = base.assumingMemoryBound(to: UInt16.self)
            embFlat.withUnsafeBufferPointer { embSrc in
                guard let eBase = embSrc.baseAddress else { return }
                for t in 0..<n {
                    let eRow = (rowOffset + t) * Self.hiddenDim
                    let tOff = t * xST
                    for d in 0..<Self.hiddenDim {
                        ptr[d * xSD + tOff] = eBase[eRow + d]
                    }
                }
            }
        }

        // cos / sin: (64, 128)
        let (cosBits, sinBits) = Self.buildRoPETables(start: start)
        for cosBuf in cosTargets {
            writeMatrix2D(cosBits, rows: Self.stepWidth, cols: Self.headDim, into: cosBuf)
        }
        for sinBuf in sinTargets {
            writeMatrix2D(sinBits, rows: Self.stepWidth, cols: Self.headDim, into: sinBuf)
        }

        // mask: (64, 576)
        let maskBits = Self.buildCausalMask(start: start)
        for maskBuf in maskTargets {
            writeMatrix2D(maskBits, rows: Self.stepWidth, cols: Self.kvCapacity + Self.stepWidth, into: maskBuf)
        }
    }

    private func writeMatrix2D(_ src: [UInt16], rows: Int, cols: Int, into buf: IOSurfaceBuffer) {
        let sRow = buf.strides[0]
        let sCol = buf.strides[1]
        buf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            let ptr = base.assumingMemoryBound(to: UInt16.self)
            src.withUnsafeBufferPointer { srcBuf in
                guard let sBase = srcBuf.baseAddress else { return }
                for r in 0..<rows {
                    let dBase = r * sRow
                    let srcOff = r * cols
                    if sCol == 1 {
                        memcpy(ptr.advanced(by: dBase), sBase.advanced(by: srcOff), cols * MemoryLayout<UInt16>.stride)
                    } else {
                        for c in 0..<cols {
                            ptr[dBase + c * sCol] = sBase[srcOff + c]
                        }
                    }
                }
            }
        }
    }

    private func copyKVNewToHistory(start: Int, count n: Int) {
        let w = min(n, Self.kvCapacity - start)
        guard w > 0 else { return }
        let rowBytes = Self.headDim * MemoryLayout<UInt16>.stride

        for c in 0..<Self.numChunks {
            for a in 0..<2 {
                for j in 0..<Self.layersPerChunk {
                    let histBuf = kvHist[c][a][j]
                    let newBuf = kvNew[c][a][j]
                    let hS0 = histBuf.strides[0]
                    let hS1 = histBuf.strides[1]
                    let hS2 = histBuf.strides[2]
                    let nS0 = newBuf.strides[0]
                    let nS1 = newBuf.strides[1]
                    let nS2 = newBuf.strides[2]

                    newBuf.withUnsafeBytes { nRaw in
                        histBuf.withUnsafeMutableBytes { hRaw in
                            guard let nBase = nRaw.baseAddress?.assumingMemoryBound(to: UInt16.self),
                                  let hBase = hRaw.baseAddress?.assumingMemoryBound(to: UInt16.self) else {
                                return
                            }
                            for kv in 0..<Self.numKVHeads {
                                for r in 0..<w {
                                    let hOff = kv * hS0 + (start + r) * hS1
                                    let nOff = kv * nS0 + r * nS1
                                    if hS2 == 1 && nS2 == 1 {
                                        memcpy(hBase.advanced(by: hOff), nBase.advanced(by: nOff), rowBytes)
                                    } else {
                                        for d in 0..<Self.headDim {
                                            hBase[hOff + d * hS2] = nBase[nOff + d * nS2]
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func copyLastRowToHeadV1(
        source: IOSurfaceBuffer,
        rowIndex: Int,
        destination: IOSurfaceBuffer
    ) {
        let sSD = source.strides[1]
        let sST = source.strides[3]
        let dSD = destination.strides[1]
        let tOff = rowIndex * sST
        source.withUnsafeBytes { sRaw in
            destination.withUnsafeMutableBytes { dRaw in
                guard let sBase = sRaw.baseAddress?.assumingMemoryBound(to: UInt16.self),
                      let dBase = dRaw.baseAddress?.assumingMemoryBound(to: UInt16.self) else {
                    return
                }
                for d in 0..<Self.hiddenDim {
                    dBase[d * dSD] = sBase[d * sSD + tOff]
                }
            }
        }
    }

    private func copyChunkYToHeadV64(
        source: IOSurfaceBuffer,
        destination: IOSurfaceBuffer,
        validRows: Int
    ) throws {
        let sSD = source.strides[1]
        let sST = source.strides[3]
        let dSD = destination.strides[1]
        let dST = destination.strides[3]
        source.withUnsafeBytes { sRaw in
            destination.withUnsafeMutableBytes { dRaw in
                guard let sBase = sRaw.baseAddress?.assumingMemoryBound(to: UInt16.self),
                      let dBase = dRaw.baseAddress?.assumingMemoryBound(to: UInt16.self) else {
                    return
                }
                memset(dBase, 0, dRaw.count)
                for t in 0..<validRows {
                    let sT = t * sST
                    let dT = t * dST
                    for d in 0..<Self.hiddenDim {
                        dBase[d * dSD + dT] = sBase[d * sSD + sT]
                    }
                }
            }
        }
    }

    private func inspectLogits(
        shards: [IOSurfaceBuffer],
        timeIndex t: Int,
        computeTopK: Bool,
        topK: Int = defaultTopK,
        minProb: Float = defaultMinAltProb,
        confidenceThreshold: Float = defaultConfidenceThreshold
    ) -> ASRLogitInspection {
        if !computeTopK {
            var bestID = 0
            var bestVal: Float = -.greatestFiniteMagnitude
            var foundFinite = false
            var nonFiniteCount = 0
            var minFinite: Float = .greatestFiniteMagnitude
            var maxFinite: Float = -.greatestFiniteMagnitude
            for (s, buf) in shards.enumerated() {
                let sV = buf.strides[1]
                let sT = buf.strides[3]
                let tOff = t * sT
                let count = buf.shape[1]
                let baseID = s * count
                buf.withUnsafeBytes { raw in
                    guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt16.self) else { return }
                    for v in 0..<count {
                        let val = Float16Codec.decode(ptr[v * sV + tOff])
                        guard val.isFinite else {
                            nonFiniteCount += 1
                            continue
                        }
                        foundFinite = true
                        if val < minFinite { minFinite = val }
                        if val > maxFinite { maxFinite = val }
                        if val > bestVal {
                            bestVal = val
                            bestID = baseID + v
                        }
                    }
                }
            }
            return ASRLogitInspection(
                argmaxID: foundFinite ? bestID : nil,
                confidence: 0,
                alternatives: [],
                hadNonFinite: nonFiniteCount > 0,
                nonFiniteCount: nonFiniteCount,
                minFinite: foundFinite ? minFinite : nil,
                maxFinite: foundFinite ? maxFinite : nil
            )
        }

        // Pass 1: find shard maxima & global top-K candidates, ignoring non-finite logits.
        var shardMax = [Float](repeating: -.greatestFiniteMagnitude, count: shards.count)
        var top: [(id: Int, logit: Float)] = []
        top.reserveCapacity(topK + 1)
        var foundFinite = false
        var nonFiniteCount = 0
        var minFinite: Float = .greatestFiniteMagnitude
        var maxFinite: Float = -.greatestFiniteMagnitude

        for (s, buf) in shards.enumerated() {
            let sV = buf.strides[1]
            let sT = buf.strides[3]
            let tOff = t * sT
            let count = buf.shape[1]
            let baseID = s * count
            var localMax: Float = -.greatestFiniteMagnitude
            buf.withUnsafeBytes { raw in
                guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt16.self) else { return }
                for v in 0..<count {
                    let val = Float16Codec.decode(ptr[v * sV + tOff])
                    guard val.isFinite else {
                        nonFiniteCount += 1
                        continue
                    }
                    foundFinite = true
                    if val < minFinite { minFinite = val }
                    if val > maxFinite { maxFinite = val }
                    if val > localMax {
                        localMax = val
                    }
                    Self.insertTopK(&top, id: baseID + v, logit: val, maxCount: topK)
                }
            }
            shardMax[s] = localMax
        }

        guard foundFinite, let best = top.first else {
            return ASRLogitInspection(
                argmaxID: nil,
                confidence: 0,
                alternatives: [],
                hadNonFinite: nonFiniteCount > 0,
                nonFiniteCount: nonFiniteCount,
                minFinite: foundFinite ? minFinite : nil,
                maxFinite: foundFinite ? maxFinite : nil
            )
        }
        let gMax = best.logit
        let cutoff = gMax - 12.0
        var sumExp: Double = 0
        for (s, buf) in shards.enumerated() where shardMax[s] >= cutoff {
            let sV = buf.strides[1]
            let sT = buf.strides[3]
            let tOff = t * sT
            let count = buf.shape[1]
            buf.withUnsafeBytes { raw in
                guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt16.self) else { return }
                for v in 0..<count {
                    let val = Float16Codec.decode(ptr[v * sV + tOff])
                    if val.isFinite && val >= cutoff {
                        sumExp += exp(Double(val - gMax))
                    }
                }
            }
        }
        let safeSum = max(sumExp, 1e-12)
        let bestProb = Float(1.0 / safeSum)
        guard bestProb < confidenceThreshold else {
            return ASRLogitInspection(
                argmaxID: best.id,
                confidence: bestProb,
                alternatives: [],
                hadNonFinite: nonFiniteCount > 0,
                nonFiniteCount: nonFiniteCount,
                minFinite: minFinite,
                maxFinite: maxFinite
            )
        }
        let candidates = top.compactMap { entry -> ASRTokenCandidate? in
            let p = Float(exp(Double(entry.logit - gMax)) / safeSum)
            guard p >= minProb else { return nil }
            return ASRTokenCandidate(tokenID: entry.id, probability: p)
        }
        return ASRLogitInspection(
            argmaxID: best.id,
            confidence: bestProb,
            alternatives: candidates,
            hadNonFinite: nonFiniteCount > 0,
            nonFiniteCount: nonFiniteCount,
            minFinite: minFinite,
            maxFinite: maxFinite
        )
    }
    #endif
}
