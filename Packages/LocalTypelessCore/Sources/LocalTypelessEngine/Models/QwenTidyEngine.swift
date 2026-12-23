// SPDX-License-Identifier: Apache-2.0
//
// Clean-room Swift runtime for Qwen3.5-0.8B-Base Tidy on Core AI (ANE),
// following the Apache-2.0 specification in `luokelabs/qwen3.5-0.8b-ane` (`tree_ane.py`, `tidy.py`).

import Foundation
import LocalTypelessIPC

#if canImport(Darwin)
import Darwin
#endif

/// Errors thrown by `QwenTidyEngine`.
public enum QwenTidyError: Error, LocalizedError, Sendable {
    case notLoaded
    case runtimeUnavailable
    case missingArtifact(String)
    case invalidManifest(String)
    case bufferLayoutMismatch(String)
    case contextOverflow(promptTokens: Int, capacity: Int)
    case nonFiniteLogits(String)

    public var errorDescription: String? {
        switch self {
        case .notLoaded:
            return "Qwen3.5-0.8B Tidy engine is not loaded."
        case .runtimeUnavailable:
            return "CoreAI / IOSurface frameworks are unavailable on this platform."
        case .missingArtifact(let path):
            return "Missing Tidy model file: \(path)."
        case .invalidManifest(let detail):
            return "Invalid lut4_c3p manifest.json: \(detail)."
        case .bufferLayoutMismatch(let detail):
            return "Tidy tensor layout mismatch: \(detail)."
        case .contextOverflow(let promptTokens, let capacity):
            return "Tidy prompt length (\(promptTokens)) exceeds KV cache capacity (\(capacity))."
        case .nonFiniteLogits(let detail):
            return "Tidy produced non-finite logits: \(detail)"
        }
    }
}

/// Result returned by a single Tidy cleanup pass.
public struct TidyResult: Sendable, Equatable {
    public let text: String
    public let totalMs: Int
    public let generatedTokens: Int
    public let calls: Int
    public let usedPrefixCache: Bool

    public init(
        text: String,
        totalMs: Int,
        generatedTokens: Int,
        calls: Int,
        usedPrefixCache: Bool
    ) {
        self.text = text
        self.totalMs = totalMs
        self.generatedTokens = generatedTokens
        self.calls = calls
        self.usedPrefixCache = usedPrefixCache
    }
}

/// Clean-room Qwen3.5-0.8B-Base tree-decoding engine (`lut4_c3p/chunk_L00-07..L16-23.aimodel` + `head.aimodel`).
///
/// Only loads entries `t2`, `t8`, and `p64` for chunks and `t2`, `t8` for head (explicitly skipping
/// `t1`, `t12`, `t16`, `t24`, `t32` to avoid M6 ANE bugs and cut compile time/memory).
/// Must be accessed sequentially (serialized via `VoicePipeline`'s dedicated ANE actor).
public final class QwenTidyEngine {
    // MARK: - Model Constants (`luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE`)

    public static let hiddenDim = 1024
    public static let vocabSize = 248_320
    public static let eosTokenID = 248_044
    public static let kvCapacity = 2048
    public static let numChunks = 3
    public static let numParts = 8
    public static let partWidth = 31_040
    public static let numKVHeads = 2
    public static let headDim = 256
    public static let rotDim = 64
    public static let ropeTheta: Double = 10_000_000.0
    public static let convRows = 3
    public static let convDim = 6144
    public static let recNV = 16
    public static let recDK = 128
    public static let recDV = 128
    /// Maximum rows committed in a single `t<T>` call (prevents fp16 DeltaNet gate underflow).
    public static let chainMax = 8
    public static let prefillThreshold = 8
    public static let prefillWidth = 64
    public static let draftMax = 7
    public static let defaultMaxNewTokens = 120
    public static let negMaskBits: UInt16 = Float16Codec.neg10000Bits

    public static let defaultGDNLayers = [0, 1, 2, 4, 5, 6]
    public static let defaultAttLayers = [3, 7]

    private static let ropeInvFreqs: [Double] = {
        let half = rotDim / 2
        return (0..<half).map { j in
            1.0 / pow(ropeTheta, Double(2 * j) / Double(rotDim))
        }
    }()

    // MARK: - Pure Static Types & Helpers (Unit-Testable Without Weights)

    /// Node inside a topological token tree (`parent = -1` attaches to committed state root).
    public struct TreeNode: Equatable, Sendable {
        public let token: Int
        public let parent: Int

        public init(token: Int, parent: Int) {
            self.token = token
            self.parent = parent
        }
    }

    /// Packed fp16 bit matrices driving DeltaNet + attention tree calls `t2` / `t8`.
    public struct TreeControlTensors: Equatable, Sendable {
        public let depths: [Int]
        /// Flat row-major `(T, T)`.
        public let anc: [UInt16]
        /// Flat row-major `(3, T, T + 3)`.
        public let tsel: [UInt16]
        /// Flat `(T,)`.
        public let cmask: [UInt16]
        /// Flat `(T,)`.
        public let clast: [UInt16]

        /// Builds exact `anc`, `tsel`, `cmask`, `clast` tensors matching `tree_ane.py:159-197`.
        public static func build(
            nodes: [TreeNode],
            width T: Int,
            commit: Int
        ) -> TreeControlTensors {
            let n = min(nodes.count, T)
            let one = Float16Codec.oneBits
            let histCols = T + convRows

            var depths = [Int](repeating: 0, count: n)
            var anc = [UInt16](repeating: 0, count: T * T)
            var tsel = [UInt16](repeating: 0, count: convRows * T * histCols)
            var cmask = [UInt16](repeating: 0, count: T)
            var clast = [UInt16](repeating: 0, count: T)

            for i in 0..<n {
                let p = nodes[i].parent
                depths[i] = p < 0 ? 0 : depths[p] + 1
                if p >= 0 && p < T {
                    let pRow = p * T
                    let iRow = i * T
                    for c in 0..<T {
                        anc[iRow + c] = anc[pRow + c]
                    }
                }
                anc[i * T + i] = one

                var a = p
                for k in 1...convRows {
                    let planeBase = (k - 1) * T * histCols + i * histCols
                    if a >= 0 {
                        tsel[planeBase + (convRows + a)] = one
                        a = nodes[a].parent
                    } else {
                        let back = k - depths[i] // 1..3 tokens before root -> history col 2, 1, 0
                        let col = convRows - back
                        if col >= 0 && col < convRows {
                            tsel[planeBase + col] = one
                        }
                    }
                }
            }

            // Padding rows act as self-roots and are never read.
            if n < T {
                for i in n..<T {
                    anc[i * T + i] = one
                }
            }

            let safeCommit = min(max(0, commit), n)
            for i in 0..<safeCommit {
                cmask[i] = one
            }
            if safeCommit > 0 {
                clast[safeCommit - 1] = one
            }

            return TreeControlTensors(
                depths: depths,
                anc: anc,
                tsel: tsel,
                cmask: cmask,
                clast: clast
            )
        }
    }

    /// Builds `valid (TP,)` and `sel_out (3, TP + 3)` tensors for `p64` prefill blocks.
    public static func buildPrefillControls(
        n: Int,
        width TP: Int = prefillWidth
    ) -> (valid: [UInt16], selOut: [UInt16]) {
        let safeN = min(max(0, n), TP)
        let one = Float16Codec.oneBits
        var valid = [UInt16](repeating: 0, count: TP)
        for i in 0..<safeN {
            valid[i] = one
        }

        let cols = TP + convRows
        var selOut = [UInt16](repeating: 0, count: convRows * cols)
        for k in 0..<convRows {
            let col = safeN + k
            if col < cols {
                selOut[k * cols + col] = one
            }
        }
        return (valid, selOut)
    }

    /// Builds partial-RoPE (`rotDim = 64` of `headDim = 256`, `theta = 1e7`) cosine/sine tables.
    public static func buildRoPETables(
        positions: [Int],
        rotDim: Int = rotDim,
        theta: Double = ropeTheta
    ) -> (cosBits: [UInt16], sinBits: [UInt16]) {
        let half = rotDim / 2
        let inv: [Double]
        if rotDim == Self.rotDim && theta == Self.ropeTheta {
            inv = Self.ropeInvFreqs
        } else {
            inv = (0..<half).map { j in 1.0 / pow(theta, Double(2 * j) / Double(rotDim)) }
        }

        var cosBits = [UInt16](repeating: 0, count: positions.count * rotDim)
        var sinBits = [UInt16](repeating: 0, count: positions.count * rotDim)
        for (t, pos) in positions.enumerated() {
            let p = Double(pos)
            let rowBase = t * rotDim
            for j in 0..<half {
                let angle = p * inv[j]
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

    /// Builds `(1, kvCapacity)` mask (`0` for `0..<pos`, `-10000` for `pos..<kvCapacity`).
    public static func buildMask(
        position: Int,
        capacity: Int = kvCapacity,
        negBits: UInt16 = negMaskBits
    ) -> [UInt16] {
        var mask = [UInt16](repeating: negBits, count: capacity)
        let valid = min(max(0, position), capacity)
        for i in 0..<valid {
            mask[i] = 0
        }
        return mask
    }

    /// Transcript-suffix draft proposal (`3 -> 2 -> 1` latest match in `rawIds`, then `out.dropLast()`).
    public static func buildDraftCandidates(
        out: [Int],
        rawIds: [Int],
        maxDraft: Int
    ) -> [Int] {
        guard maxDraft > 0, !out.isEmpty else { return [] }
        let sources: [[Int]] = [rawIds, Array(out.dropLast())]
        for src in sources {
            guard src.count >= 2 else { continue }
            for suffixLen in [3, 2, 1] {
                guard out.count >= suffixLen, src.count > suffixLen else { continue }
                let suffixStart = out.count - suffixLen
                var i = src.count - suffixLen - 1
                while i >= 0 {
                    var matched = true
                    for j in 0..<suffixLen where src[i + j] != out[suffixStart + j] {
                        matched = false
                        break
                    }
                    if matched {
                        let start = i + suffixLen
                        let end = min(src.count, start + maxDraft)
                        return Array(src[start..<end])
                    }
                    i -= 1
                }
            }
        }
        return []
    }

    /// Returns `true` when the tokenized full prompt begins with the exact cached prefix token IDs.
    public static func prefixSeamMatches(promptIDs: [Int], headIDs: [Int]) -> Bool {
        !headIDs.isEmpty &&
            promptIDs.count >= headIDs.count &&
            Array(promptIDs.prefix(headIDs.count)) == headIDs
    }

    /// Checked 8-part LM head argmax using per-partition maxima `pmRow`, guarding against NaN/Inf.
    public static func checkedFastArgmaxFromPartMax(
        pmRow: [Float],
        logitsRow: [Float],
        partWidth: Int = partWidth
    ) throws -> Int {
        guard !pmRow.isEmpty, !logitsRow.isEmpty, partWidth > 0 else {
            throw QwenTidyError.nonFiniteLogits("Empty partition maxima or logits row.")
        }
        var bestPart: Int?
        var bestPartMax: Float = -.greatestFiniteMagnitude
        var nonFinitePM = 0
        for p in 0..<pmRow.count {
            let val = pmRow[p]
            guard val.isFinite else {
                nonFinitePM += 1
                continue
            }
            if val > bestPartMax {
                bestPartMax = val
                bestPart = p
            }
        }
        if nonFinitePM > 0 {
            DiagnosticsLog.shared.warning("tidy", "Non-finite pm entries (\(nonFinitePM)/\(pmRow.count)) in argmax.")
        }
        guard let chosenPart = bestPart else {
            let detail = "All \(pmRow.count) partition maxima are non-finite."
            DiagnosticsLog.shared.warning("tidy", detail)
            throw QwenTidyError.nonFiniteLogits(detail)
        }
        let start = min(chosenPart * partWidth, max(0, logitsRow.count - 1))
        let end = min(logitsRow.count, start + partWidth)
        var bestIdx: Int?
        var bestVal: Float = -.greatestFiniteMagnitude
        var nonFiniteLogits = 0
        for v in start..<end {
            let val = logitsRow[v]
            guard val.isFinite else {
                nonFiniteLogits += 1
                continue
            }
            if val > bestVal {
                bestVal = val
                bestIdx = v
            }
        }
        if nonFiniteLogits > 0 {
            DiagnosticsLog.shared.warning(
                "tidy",
                "Non-finite logits (\(nonFiniteLogits)/\(end - start)) in partition \(chosenPart)."
            )
        }
        guard let chosenIdx = bestIdx else {
            let detail = "All logits in partition \(chosenPart) [\(start)..<\(end)] are non-finite."
            DiagnosticsLog.shared.warning("tidy", detail)
            throw QwenTidyError.nonFiniteLogits(detail)
        }
        return chosenIdx
    }

    /// Fast 8-part LM head argmax using per-partition maxima `pmRow`.
    /// Falls back to `eosTokenID` (never token `0`) if inputs are empty or all non-finite.
    public static func fastArgmaxFromPartMax(
        pmRow: [Float],
        logitsRow: [Float],
        partWidth: Int = partWidth
    ) -> Int {
        do {
            return try checkedFastArgmaxFromPartMax(pmRow: pmRow, logitsRow: logitsRow, partWidth: partWidth)
        } catch {
            DiagnosticsLog.shared.warning("tidy", "fastArgmaxFromPartMax fallback to EOS: \(error)")
            return Self.eosTokenID
        }
    }

    /// Detects degenerate repetition loops on partial/live utterances without flagging natural repeats.
    public static func hasRunawayRepeat(_ tokens: [Int]) -> Bool {
        let count = tokens.count
        guard count >= 8 else { return false }

        // Single token repeated 8+ consecutive times.
        let tail = tokens[count - 1]
        var sameRun = 1
        var idx = count - 2
        while idx >= 0 && tokens[idx] == tail {
            sameRun += 1
            if sameRun >= 8 { return true }
            idx -= 1
        }

        // Short n-gram (2..16 tokens) repeated 4+ consecutive times.
        let maxShortPeriod = min(16, count / 4)
        if maxShortPeriod >= 2 {
            for p in 2...maxShortPeriod {
                if hasConsecutiveTrailingRepeat(tokens, period: p, repetitions: 4) {
                    return true
                }
            }
        }

        // Longer phrase (17..32 tokens) repeated 3+ consecutive times.
        let maxLongPeriod = min(32, count / 3)
        if maxLongPeriod >= 17 {
            for p in 17...maxLongPeriod {
                if hasConsecutiveTrailingRepeat(tokens, period: p, repetitions: 3) {
                    return true
                }
            }
        }
        return false
    }

    private static func hasConsecutiveTrailingRepeat(
        _ tokens: [Int],
        period: Int,
        repetitions: Int
    ) -> Bool {
        let count = tokens.count
        let span = period * repetitions
        guard count >= span else { return false }
        let baseStart = count - period
        for r in 1..<repetitions {
            let cmpStart = count - (r + 1) * period
            for k in 0..<period where tokens[cmpStart + k] != tokens[baseStart + k] {
                return false
            }
        }
        return true
    }

    /// Trims decoded output at the first line break (`\n` / `\r`).
    public static func cleanOutputLine(_ decoded: String) -> String {
        let line = decoded.split(maxSplits: 1, omittingEmptySubsequences: false, whereSeparator: { $0.isNewline }).first
            .map(String.init) ?? decoded
        return line.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Manifest Parsing

    private struct Lut4Manifest: Decodable {
        struct ChunkEntry: Decodable {
            let file: String
            let att_j: [Int]
            let gdn_j: [Int]
        }

        let head: String
        let chunks: [ChunkEntry]
    }

    private struct ChunkLayout {
        let file: String
        let attLayers: [Int]
        let gdnLayers: [Int]
    }

    private struct PrefixSnapshot {
        let presetID: String
        let headIDs: [Int]
        let pos: Int
        let lastArg: Int
        let recData: [[Int: Data]] // [chunk][gdnLayer]
        let convData: [[Int: Data]] // [chunk][gdnLayer]
    }

    // MARK: - Runtime State

    private var tokenizer: QwenBPETokenizer?
    private var embedMatrix: MmapMatrix?
    private var chunkLayouts: [ChunkLayout] = []
    private var cachedPrefix: PrefixSnapshot?
    private var currentPos = 0
    private var lastArg = 0
    private var loadedDirectory: URL?

    #if canImport(CoreAI) && canImport(IOSurface)
    private struct TreeEntry {
        let width: Int
        let x: IOSurfaceBuffer
        let cos: IOSurfaceBuffer
        let sin: IOSurfaceBuffer
        let anc: IOSurfaceBuffer
        let tsel: IOSurfaceBuffer
        let cmask: IOSurfaceBuffer
        let clast: IOSurfaceBuffer
        let maskTargets: [IOSurfaceBuffer]
        let chunkBindings: [CoreAIBinding]
        let chunkOutputsY: [IOSurfaceBuffer]
        let chunkToNextCopy: [IOSurfaceBuffer?]
        let headBinding: CoreAIBinding
        let lastChunkY: IOSurfaceBuffer
        let headInputX: IOSurfaceBuffer
        let needsCopyChunkToHead: Bool
        let rowsOut: [[Int: IOSurfaceBuffer]]
        let recOut: [[Int: IOSurfaceBuffer]]
        let kNew: [[Int: IOSurfaceBuffer]]
        let vNew: [[Int: IOSurfaceBuffer]]
        let logits: IOSurfaceBuffer
        let pm: IOSurfaceBuffer
        let ps: IOSurfaceBuffer
    }

    private struct PrefillEntry {
        let width: Int
        let x: IOSurfaceBuffer
        let cos: IOSurfaceBuffer
        let sin: IOSurfaceBuffer
        let valid: IOSurfaceBuffer
        let selOut: IOSurfaceBuffer
        let maskTargets: [IOSurfaceBuffer]
        let chunkBindings: [CoreAIBinding]
        let chunkOutputsY: [IOSurfaceBuffer]
        let chunkToNextCopy: [IOSurfaceBuffer?]
        let lastChunkY: IOSurfaceBuffer
        let convNew: [[Int: IOSurfaceBuffer]]
        let recOut: [[Int: IOSurfaceBuffer]]
        let kNew: [[Int: IOSurfaceBuffer]]
        let vNew: [[Int: IOSurfaceBuffer]]
    }

    private var chunkSessions: [CoreAISession] = []
    private var headSession: CoreAISession?
    private var maskBuffer: IOSurfaceBuffer?
    private var maskTargets: [IOSurfaceBuffer] = []
    private var kvBuffers: [[Int: (k: IOSurfaceBuffer, v: IOSurfaceBuffer)]] = []
    private var convBuffers: [[Int: IOSurfaceBuffer]] = []
    private var recBuffers: [[Int: IOSurfaceBuffer]] = []
    private var treeEntries: [Int: TreeEntry] = [:]
    private var prefillEntry: PrefillEntry?
    private var headOnlyX: IOSurfaceBuffer?
    private var headOnlyBinding: CoreAIBinding?
    private var headOnlyLogits: IOSurfaceBuffer?
    private var headOnlyPM: IOSurfaceBuffer?
    #endif

    internal var hasCachedPrefix: Bool {
        cachedPrefix != nil
    }

    internal func seedPrefixCacheForTesting(presetID: String, headIDs: [Int]) {
        cachedPrefix = PrefixSnapshot(
            presetID: presetID,
            headIDs: headIDs,
            pos: headIDs.count,
            lastArg: 0,
            recData: [],
            convData: []
        )
    }

    internal func invalidatePrefixCacheAndReset() {
        cachedPrefix = nil
        #if canImport(CoreAI) && canImport(IOSurface)
        resetState()
        #else
        currentPos = 0
        lastArg = 0
        #endif
    }

    public var isLoaded: Bool {
        #if canImport(CoreAI) && canImport(IOSurface)
        return headSession != nil &&
            chunkSessions.count == chunkLayouts.count &&
            !chunkLayouts.isEmpty &&
            embedMatrix != nil &&
            tokenizer != nil &&
            treeEntries[2] != nil &&
            treeEntries[8] != nil &&
            prefillEntry != nil
        #else
        return false
        #endif
    }

    public init() {}

    deinit {
        unload()
    }

    /// Loads `lut4_c3p` chunks (`t2`, `t8`, `p64` only), `head.aimodel` (`t2`, `t8` only),
    /// `embed_tokens_fp16.npy` (mmap), and `tokenizer.json` sequentially.
    public func load(
        modelDirectory: URL,
        onStatus: (@Sendable (String) -> Void)? = nil
    ) async throws {
        #if canImport(CoreAI) && canImport(IOSurface)
        if isLoaded && loadedDirectory == modelDirectory {
            return
        }
        unload()
        ANEEnvironment.configureBondedCompileMode()
        let loadStart = CFAbsoluteTimeGetCurrent()
        DiagnosticsLog.shared.info("tidy", "Loading Qwen3.5-0.8B Tidy from \(modelDirectory.lastPathComponent)…")

        do {
            let fm = FileManager.default
            let buildDir = modelDirectory.appendingPathComponent("lut4_c3p", isDirectory: true)
            let embedURL = modelDirectory.appendingPathComponent("embed_tokens_fp16.npy")
            guard fm.fileExists(atPath: embedURL.path) else {
                throw QwenTidyError.missingArtifact(embedURL.path)
            }

            let manifestURL = buildDir.appendingPathComponent("manifest.json")
            let headFile: String
            let layouts: [ChunkLayout]
            if fm.fileExists(atPath: manifestURL.path) {
                let data = try Data(contentsOf: manifestURL)
                let manifest = try JSONDecoder().decode(Lut4Manifest.self, from: data)
                guard !manifest.chunks.isEmpty else {
                    throw QwenTidyError.invalidManifest("No chunk entries found.")
                }
                headFile = manifest.head
                layouts = manifest.chunks.map {
                    ChunkLayout(file: $0.file, attLayers: $0.att_j, gdnLayers: $0.gdn_j)
                }
            } else {
                headFile = "head.aimodel"
                layouts = [
                    ChunkLayout(file: "chunk_L00-07.aimodel", attLayers: Self.defaultAttLayers, gdnLayers: Self.defaultGDNLayers),
                    ChunkLayout(file: "chunk_L08-15.aimodel", attLayers: Self.defaultAttLayers, gdnLayers: Self.defaultGDNLayers),
                    ChunkLayout(file: "chunk_L16-23.aimodel", attLayers: Self.defaultAttLayers, gdnLayers: Self.defaultGDNLayers)
                ]
            }

            let headURL = buildDir.appendingPathComponent(headFile, isDirectory: true)
            guard fm.fileExists(atPath: headURL.path) else {
                throw QwenTidyError.missingArtifact(headURL.path)
            }
            for layout in layouts {
                let url = buildDir.appendingPathComponent(layout.file, isDirectory: true)
                guard fm.fileExists(atPath: url.path) else {
                    throw QwenTidyError.missingArtifact(url.path)
                }
            }

            onStatus?("Loading Tidy tokenizer & embeddings…")
            let tTok0 = CFAbsoluteTimeGetCurrent()
            let tok = try QwenBPETokenizer(modelDirectory: modelDirectory)
            let emb = try MmapMatrix.openNumPyFloat16(
                at: embedURL,
                expectedColumns: Self.hiddenDim,
                expectedRows: Self.vocabSize
            )
            let tokMs = Int(((CFAbsoluteTimeGetCurrent() - tTok0) * 1000.0).rounded())
            DiagnosticsLog.shared.info("tidy", "Loaded tokenizer & embeddings in \(tokMs) ms.")

            // Load chunks sequentially, loading ONLY t2, t8, p64 (never t1/t12/t16/t24/t32!).
            var sessions: [CoreAISession] = []
            sessions.reserveCapacity(layouts.count)
            let tCompile0 = CFAbsoluteTimeGetCurrent()
            for (idx, layout) in layouts.enumerated() {
                onStatus?("Compiling Tidy chunk \(idx + 1)/\(layouts.count)…")
                let url = buildDir.appendingPathComponent(layout.file, isDirectory: true)
                let session = try await CoreAISession.loadModel(
                    at: url,
                    functions: ["t2", "t8", "p64"],
                    compute: .neuralEngine,
                    clearCacheOnRetry: true
                )
                sessions.append(session)
            }

            onStatus?("Compiling Tidy LM head…")
            let headSess = try await CoreAISession.loadModel(
                at: headURL,
                functions: ["t2", "t8"],
                compute: .neuralEngine,
                clearCacheOnRetry: true
            )
            let compileMs = Int(((CFAbsoluteTimeGetCurrent() - tCompile0) * 1000.0).rounded())
            DiagnosticsLog.shared.info("tidy", "Compiled \(layouts.count) Tidy chunks + head in \(compileMs) ms.")

            // Allocate shared state buffers once from t2 descriptors and validate every entry matches layout.
            let baseChunkFns = try sessions.map { try $0.function(named: "t2") }
            let maskBuf = try baseChunkFns[0].makeInputBuffer(named: "mask")
            var allMaskTargets: [IOSurfaceBuffer] = [maskBuf]

            func resolveMaskBuffer(for fn: CoreAIFunction, entryName: String, chunkIndex: Int) throws -> IOSurfaceBuffer {
                guard let spec = fn.inputs["mask"] else {
                    throw QwenTidyError.bufferLayoutMismatch("\(entryName) chunk\(chunkIndex) missing 'mask' descriptor.")
                }
                if let existing = allMaskTargets.first(where: { $0.matchesLayout(of: spec) }) {
                    return existing
                }
                DiagnosticsLog.shared.warning(
                    "tidy",
                    "\(entryName) chunk\(chunkIndex) 'mask' layout differs — expects scalar=\(spec.scalarType.rawValue) shape=\(spec.shape) strides=\(spec.preferredStrides), base strides=\(maskBuf.strides); allocating separate mask buffer."
                )
                let dedicated = try fn.makeInputBuffer(named: "mask")
                allMaskTargets.append(dedicated)
                return dedicated
            }

            func validateSharedStateBuffer(
                _ buffer: IOSurfaceBuffer,
                for fn: CoreAIFunction,
                inputName: String,
                entryName: String,
                chunkIndex: Int
            ) throws {
                guard let spec = fn.inputs[inputName] else {
                    throw QwenTidyError.bufferLayoutMismatch("\(entryName) chunk\(chunkIndex) missing '\(inputName)' descriptor.")
                }
                if let mismatch = spec.layoutMismatchDescription(
                    context: "\(entryName) chunk\(chunkIndex) shared state '\(inputName)' (allocated from t2)",
                    scalarType: buffer.scalarType,
                    shape: buffer.shape,
                    strides: buffer.strides
                ) {
                    DiagnosticsLog.shared.error("tidy", mismatch)
                    throw QwenTidyError.bufferLayoutMismatch(mismatch)
                }
            }

            var kvBufs: [[Int: (k: IOSurfaceBuffer, v: IOSurfaceBuffer)]] = []
            var convBufs: [[Int: IOSurfaceBuffer]] = []
            var recBufs: [[Int: IOSurfaceBuffer]] = []
            for (i, layout) in layouts.enumerated() {
                let fn = baseChunkFns[i]
                var cKV: [Int: (k: IOSurfaceBuffer, v: IOSurfaceBuffer)] = [:]
                for j in layout.attLayers {
                    let k = try fn.makeInputBuffer(named: "k\(j)")
                    let v = try fn.makeInputBuffer(named: "v\(j)")
                    cKV[j] = (k: k, v: v)
                }
                var cConv: [Int: IOSurfaceBuffer] = [:]
                var cRec: [Int: IOSurfaceBuffer] = [:]
                for j in layout.gdnLayers {
                    cConv[j] = try fn.makeInputBuffer(named: "conv\(j)")
                    cRec[j] = try fn.makeInputBuffer(named: "rec\(j)")
                }
                kvBufs.append(cKV)
                convBufs.append(cConv)
                recBufs.append(cRec)
            }

            // Build t2 and t8 tree entries.
            var builtTrees: [Int: TreeEntry] = [:]
            for T in [2, 8] {
                let fnName = "t\(T)"
                let cFns = try sessions.map { try $0.function(named: fnName) }
                let hFn = try headSess.function(named: fnName)

                let xBuf = try cFns[0].makeInputBuffer(named: "x")
                let cosBuf = try cFns[0].makeInputBuffer(named: "cos")
                let sinBuf = try cFns[0].makeInputBuffer(named: "sin")
                let ancBuf = try cFns[0].makeInputBuffer(named: "anc")
                let tselBuf = try cFns[0].makeInputBuffer(named: "tsel")
                let cmaskBuf = try cFns[0].makeInputBuffer(named: "cmask")
                let clastBuf = try cFns[0].makeInputBuffer(named: "clast")

                var yChain: [IOSurfaceBuffer] = []
                var copyTargets = [IOSurfaceBuffer?](repeating: nil, count: layouts.count)
                for i in 0..<(layouts.count - 1) {
                    guard let outSpec = cFns[i].outputs["y"],
                          let inSpec = cFns[i + 1].inputs["x"] else {
                        throw QwenTidyError.bufferLayoutMismatch("\(fnName) missing chunk\(i) 'y' or chunk\(i + 1) 'x' descriptor.")
                    }
                    let nextInput = try cFns[i + 1].makeInputBuffer(named: "x")
                    if !nextInput.matchesLayout(of: outSpec) {
                        DiagnosticsLog.shared.warning(
                            "tidy",
                            "\(fnName) chunk\(i).y -> chunk\(i + 1).x layout mismatch — out=(\(outSpec.scalarType.rawValue), \(outSpec.shape), \(outSpec.preferredStrides)) in=(\(inSpec.scalarType.rawValue), \(inSpec.shape), \(inSpec.preferredStrides)); allocating separate surface and copying."
                        )
                        yChain.append(try cFns[i].makeOutputBuffer(named: "y"))
                        copyTargets[i] = nextInput
                    } else {
                        yChain.append(nextInput)
                    }
                }
                let hX = try hFn.makeInputBuffer(named: "x")
                guard let lastYSpec = cFns[layouts.count - 1].outputs["y"],
                      let hXSpec = hFn.inputs["x"] else {
                    throw QwenTidyError.bufferLayoutMismatch("Missing output 'y' or head 'x' on final chunk \(fnName).")
                }
                let needsCopy = !hX.matchesLayout(of: lastYSpec)
                if needsCopy {
                    DiagnosticsLog.shared.warning(
                        "tidy",
                        "\(fnName) lastChunk.y -> head.x layout mismatch — out=(\(lastYSpec.scalarType.rawValue), \(lastYSpec.shape), \(lastYSpec.preferredStrides)) in=(\(hXSpec.scalarType.rawValue), \(hXSpec.shape), \(hXSpec.preferredStrides)); allocating separate surface and copying."
                    )
                }
                let lastY = needsCopy ? try cFns[layouts.count - 1].makeOutputBuffer(named: "y") : hX
                yChain.append(lastY)

                var cBindings: [CoreAIBinding] = []
                var entryMasks: [IOSurfaceBuffer] = []
                var rowsMaps: [[Int: IOSurfaceBuffer]] = []
                var recOutMaps: [[Int: IOSurfaceBuffer]] = []
                var kNewMaps: [[Int: IOSurfaceBuffer]] = []
                var vNewMaps: [[Int: IOSurfaceBuffer]] = []

                for (i, layout) in layouts.enumerated() {
                    let fn = cFns[i]
                    let entryMask = try resolveMaskBuffer(for: fn, entryName: fnName, chunkIndex: i)
                    if !entryMasks.contains(where: { ObjectIdentifier($0) == ObjectIdentifier(entryMask) }) {
                        entryMasks.append(entryMask)
                    }
                    // Validate shared control inputs against chunk 0 buffers when i > 0.
                    if i > 0 {
                        for (name, buf) in [("cos", cosBuf), ("sin", sinBuf), ("anc", ancBuf), ("tsel", tselBuf), ("cmask", cmaskBuf), ("clast", clastBuf)] {
                            guard let spec = fn.inputs[name] else {
                                throw QwenTidyError.bufferLayoutMismatch("\(fnName) chunk\(i) missing input '\(name)'.")
                            }
                            if let mismatch = spec.layoutMismatchDescription(
                                context: "\(fnName) chunk\(i) shared input '\(name)'",
                                scalarType: buf.scalarType,
                                shape: buf.shape,
                                strides: buf.strides
                            ) {
                                DiagnosticsLog.shared.error("tidy", mismatch)
                                throw QwenTidyError.bufferLayoutMismatch(mismatch)
                            }
                        }
                    }

                    var ins: [String: IOSurfaceBuffer] = [
                        "x": i == 0 ? xBuf : (copyTargets[i - 1] ?? yChain[i - 1]),
                        "mask": entryMask,
                        "cos": cosBuf,
                        "sin": sinBuf,
                        "anc": ancBuf,
                        "tsel": tselBuf,
                        "cmask": cmaskBuf,
                        "clast": clastBuf
                    ]
                    var outs: [String: IOSurfaceBuffer] = ["y": yChain[i]]
                    var rMap: [Int: IOSurfaceBuffer] = [:]
                    var roMap: [Int: IOSurfaceBuffer] = [:]
                    var knMap: [Int: IOSurfaceBuffer] = [:]
                    var vnMap: [Int: IOSurfaceBuffer] = [:]

                    for j in layout.gdnLayers {
                        guard let convBuf = convBufs[i][j], let recBuf = recBufs[i][j] else {
                            throw QwenTidyError.bufferLayoutMismatch("\(fnName) chunk\(i) missing GDN state buffers for layer \(j).")
                        }
                        try validateSharedStateBuffer(convBuf, for: fn, inputName: "conv\(j)", entryName: fnName, chunkIndex: i)
                        try validateSharedStateBuffer(recBuf, for: fn, inputName: "rec\(j)", entryName: fnName, chunkIndex: i)
                        ins["conv\(j)"] = convBuf
                        ins["rec\(j)"] = recBuf
                        let rows = try fn.makeOutputBuffer(named: "rows\(j)")
                        let ro = try fn.makeOutputBuffer(named: "rec_out\(j)")
                        outs["rows\(j)"] = rows
                        outs["rec_out\(j)"] = ro
                        rMap[j] = rows
                        roMap[j] = ro
                    }
                    for j in layout.attLayers {
                        guard let kvPair = kvBufs[i][j] else {
                            throw QwenTidyError.bufferLayoutMismatch("\(fnName) chunk\(i) missing KV state buffers for layer \(j).")
                        }
                        try validateSharedStateBuffer(kvPair.k, for: fn, inputName: "k\(j)", entryName: fnName, chunkIndex: i)
                        try validateSharedStateBuffer(kvPair.v, for: fn, inputName: "v\(j)", entryName: fnName, chunkIndex: i)
                        ins["k\(j)"] = kvPair.k
                        ins["v\(j)"] = kvPair.v
                        let kn = try fn.makeOutputBuffer(named: "k\(j)_new")
                        let vn = try fn.makeOutputBuffer(named: "v\(j)_new")
                        outs["k\(j)_new"] = kn
                        outs["v\(j)_new"] = vn
                        knMap[j] = kn
                        vnMap[j] = vn
                    }

                    cBindings.append(try fn.prepareBinding(inputs: ins, outputs: outs))
                    rowsMaps.append(rMap)
                    recOutMaps.append(roMap)
                    kNewMaps.append(knMap)
                    vNewMaps.append(vnMap)
                }

                let logitsBuf = try hFn.makeOutputBuffer(named: "logits")
                let pmBuf = try hFn.makeOutputBuffer(named: "pm")
                let psBuf = try hFn.makeOutputBuffer(named: "ps")
                let hBind = try hFn.prepareBinding(
                    inputs: ["x": hX],
                    outputs: ["logits": logitsBuf, "pm": pmBuf, "ps": psBuf]
                )

                builtTrees[T] = TreeEntry(
                    width: T,
                    x: xBuf,
                    cos: cosBuf,
                    sin: sinBuf,
                    anc: ancBuf,
                    tsel: tselBuf,
                    cmask: cmaskBuf,
                    clast: clastBuf,
                    maskTargets: entryMasks,
                    chunkBindings: cBindings,
                    chunkOutputsY: yChain,
                    chunkToNextCopy: copyTargets,
                    headBinding: hBind,
                    lastChunkY: lastY,
                    headInputX: hX,
                    needsCopyChunkToHead: needsCopy,
                    rowsOut: rowsMaps,
                    recOut: recOutMaps,
                    kNew: kNewMaps,
                    vNew: vNewMaps,
                    logits: logitsBuf,
                    pm: pmBuf,
                    ps: psBuf
                )
            }

            // Build p64 prefill entry.
            let pFns = try sessions.map { try $0.function(named: "p64") }
            let pX = try pFns[0].makeInputBuffer(named: "x")
            let pCos = try pFns[0].makeInputBuffer(named: "cos")
            let pSin = try pFns[0].makeInputBuffer(named: "sin")
            let pValid = try pFns[0].makeInputBuffer(named: "valid")
            let pSelOut = try pFns[0].makeInputBuffer(named: "sel_out")

            var pYChain: [IOSurfaceBuffer] = []
            var pCopyTargets = [IOSurfaceBuffer?](repeating: nil, count: layouts.count)
            for i in 0..<(layouts.count - 1) {
                guard let outSpec = pFns[i].outputs["y"],
                      let inSpec = pFns[i + 1].inputs["x"] else {
                    throw QwenTidyError.bufferLayoutMismatch("p64 missing chunk\(i) 'y' or chunk\(i + 1) 'x' descriptor.")
                }
                let nextInput = try pFns[i + 1].makeInputBuffer(named: "x")
                if !nextInput.matchesLayout(of: outSpec) {
                    DiagnosticsLog.shared.warning(
                        "tidy",
                        "p64 chunk\(i).y -> chunk\(i + 1).x layout mismatch — out=(\(outSpec.scalarType.rawValue), \(outSpec.shape), \(outSpec.preferredStrides)) in=(\(inSpec.scalarType.rawValue), \(inSpec.shape), \(inSpec.preferredStrides)); allocating separate surface and copying."
                    )
                    pYChain.append(try pFns[i].makeOutputBuffer(named: "y"))
                    pCopyTargets[i] = nextInput
                } else {
                    pYChain.append(nextInput)
                }
            }
            let pLastY = try pFns[layouts.count - 1].makeOutputBuffer(named: "y")
            pYChain.append(pLastY)

            var pBindings: [CoreAIBinding] = []
            var pMaskTargets: [IOSurfaceBuffer] = []
            var pConvNew: [[Int: IOSurfaceBuffer]] = []
            var pRecOut: [[Int: IOSurfaceBuffer]] = []
            var pKNew: [[Int: IOSurfaceBuffer]] = []
            var pVNew: [[Int: IOSurfaceBuffer]] = []
            for (i, layout) in layouts.enumerated() {
                let fn = pFns[i]
                let entryMask = try resolveMaskBuffer(for: fn, entryName: "p64", chunkIndex: i)
                if !pMaskTargets.contains(where: { ObjectIdentifier($0) == ObjectIdentifier(entryMask) }) {
                    pMaskTargets.append(entryMask)
                }
                if i > 0 {
                    for (name, buf) in [("cos", pCos), ("sin", pSin), ("valid", pValid), ("sel_out", pSelOut)] {
                        guard let spec = fn.inputs[name] else {
                            throw QwenTidyError.bufferLayoutMismatch("p64 chunk\(i) missing input '\(name)'.")
                        }
                        if let mismatch = spec.layoutMismatchDescription(
                            context: "p64 chunk\(i) shared input '\(name)'",
                            scalarType: buf.scalarType,
                            shape: buf.shape,
                            strides: buf.strides
                        ) {
                            DiagnosticsLog.shared.error("tidy", mismatch)
                            throw QwenTidyError.bufferLayoutMismatch(mismatch)
                        }
                    }
                }

                var ins: [String: IOSurfaceBuffer] = [
                    "x": i == 0 ? pX : (pCopyTargets[i - 1] ?? pYChain[i - 1]),
                    "mask": entryMask,
                    "cos": pCos,
                    "sin": pSin,
                    "valid": pValid,
                    "sel_out": pSelOut
                ]
                var outs: [String: IOSurfaceBuffer] = ["y": pYChain[i]]
                var cnMap: [Int: IOSurfaceBuffer] = [:]
                var roMap: [Int: IOSurfaceBuffer] = [:]
                var knMap: [Int: IOSurfaceBuffer] = [:]
                var vnMap: [Int: IOSurfaceBuffer] = [:]

                for j in layout.gdnLayers {
                    guard let convBuf = convBufs[i][j], let recBuf = recBufs[i][j] else {
                        throw QwenTidyError.bufferLayoutMismatch("p64 chunk\(i) missing GDN state buffers for layer \(j).")
                    }
                    try validateSharedStateBuffer(convBuf, for: fn, inputName: "conv\(j)", entryName: "p64", chunkIndex: i)
                    try validateSharedStateBuffer(recBuf, for: fn, inputName: "rec\(j)", entryName: "p64", chunkIndex: i)
                    ins["conv\(j)"] = convBuf
                    ins["rec\(j)"] = recBuf
                    let cn = try fn.makeOutputBuffer(named: "conv_new\(j)")
                    let ro = try fn.makeOutputBuffer(named: "rec_out\(j)")
                    outs["conv_new\(j)"] = cn
                    outs["rec_out\(j)"] = ro
                    cnMap[j] = cn
                    roMap[j] = ro
                }
                for j in layout.attLayers {
                    guard let kvPair = kvBufs[i][j] else {
                        throw QwenTidyError.bufferLayoutMismatch("p64 chunk\(i) missing KV state buffers for layer \(j).")
                    }
                    try validateSharedStateBuffer(kvPair.k, for: fn, inputName: "k\(j)", entryName: "p64", chunkIndex: i)
                    try validateSharedStateBuffer(kvPair.v, for: fn, inputName: "v\(j)", entryName: "p64", chunkIndex: i)
                    ins["k\(j)"] = kvPair.k
                    ins["v\(j)"] = kvPair.v
                    let kn = try fn.makeOutputBuffer(named: "k\(j)_new")
                    let vn = try fn.makeOutputBuffer(named: "v\(j)_new")
                    outs["k\(j)_new"] = kn
                    outs["v\(j)_new"] = vn
                    knMap[j] = kn
                    vnMap[j] = vn
                }

                pBindings.append(try fn.prepareBinding(inputs: ins, outputs: outs))
                pConvNew.append(cnMap)
                pRecOut.append(roMap)
                pKNew.append(knMap)
                pVNew.append(vnMap)
            }

            let builtPrefill = PrefillEntry(
                width: Self.prefillWidth,
                x: pX,
                cos: pCos,
                sin: pSin,
                valid: pValid,
                selOut: pSelOut,
                maskTargets: pMaskTargets,
                chunkBindings: pBindings,
                chunkOutputsY: pYChain,
                chunkToNextCopy: pCopyTargets,
                lastChunkY: pLastY,
                convNew: pConvNew,
                recOut: pRecOut,
                kNew: pKNew,
                vNew: pVNew
            )

            // Head-alone binding using t2 (since head.aimodel has no t1 or p64).
            // Reuses t2's output logit/pm/ps surfaces with its own tiny 4 KB x input buffer.
            guard let t2Entry = builtTrees[2] else {
                throw QwenTidyError.bufferLayoutMismatch("t2 tree entry missing.")
            }
            let hT2Fn = try headSess.function(named: "t2")
            let hAloneX = try hT2Fn.makeInputBuffer(named: "x")
            let hAloneBind = try hT2Fn.prepareBinding(
                inputs: ["x": hAloneX],
                outputs: [
                    "logits": t2Entry.logits,
                    "pm": t2Entry.pm,
                    "ps": t2Entry.ps
                ]
            )

            self.tokenizer = tok
            self.embedMatrix = emb
            self.chunkLayouts = layouts
            self.chunkSessions = sessions
            self.headSession = headSess
            self.maskBuffer = maskBuf
            self.maskTargets = allMaskTargets
            self.kvBuffers = kvBufs
            self.convBuffers = convBufs
            self.recBuffers = recBufs
            self.treeEntries = builtTrees
            self.prefillEntry = builtPrefill
            self.headOnlyX = hAloneX
            self.headOnlyBinding = hAloneBind
            self.headOnlyLogits = t2Entry.logits
            self.headOnlyPM = t2Entry.pm
            self.loadedDirectory = modelDirectory
            self.cachedPrefix = nil
            resetState()

            let totalLoadMs = Int(((CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0).rounded())
            DiagnosticsLog.shared.info("tidy", "Qwen3.5-0.8B Tidy ready in \(totalLoadMs) ms (maskTargets=\(allMaskTargets.count)).")
        } catch {
            let totalLoadMs = Int(((CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0).rounded())
            DiagnosticsLog.shared.error("tidy", "Qwen3.5-0.8B Tidy load failed after \(totalLoadMs) ms: \(error)")
            unload()
            throw error
        }
        #else
        _ = modelDirectory
        _ = onStatus
        throw QwenTidyError.runtimeUnavailable
        #endif
    }

    /// Releases CoreAI models, IOSurfaces, prefix snapshots, tokenizer, and mmap embeddings.
    public func unload() {
        #if canImport(CoreAI) && canImport(IOSurface)
        treeEntries.removeAll()
        prefillEntry = nil
        headOnlyBinding = nil
        headOnlyX = nil
        headOnlyLogits = nil
        headOnlyPM = nil
        maskBuffer = nil
        maskTargets.removeAll()
        kvBuffers.removeAll()
        convBuffers.removeAll()
        recBuffers.removeAll()
        for s in chunkSessions { s.unload() }
        chunkSessions.removeAll()
        headSession?.unload()
        headSession = nil
        #endif

        cachedPrefix = nil
        chunkLayouts.removeAll()
        embedMatrix?.close()
        embedMatrix = nil
        tokenizer = nil
        loadedDirectory = nil
        currentPos = 0
        lastArg = 0
    }

    /// Cleans up a raw ASR transcript using the specified `PromptPreset`, prefix cache, and draft decoding.
    public func tidy(
        rawTranscript: String,
        preset: PromptPreset,
        maxNewTokens: Int = defaultMaxNewTokens
    ) async throws -> TidyResult {
        let trimmedInput = rawTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedInput.isEmpty, preset.enabled else {
            return TidyResult(text: trimmedInput, totalMs: 0, generatedTokens: 0, calls: 0, usedPrefixCache: false)
        }

        #if canImport(CoreAI) && canImport(IOSurface)
        guard isLoaded, let tok = tokenizer else {
            throw QwenTidyError.notLoaded
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let singleLine = trimmedInput
            .replacingOccurrences(of: "\r\n", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedRaw = PromptPreset.normalizeFullWidthPunctuationIfNoCJK(singleLine)
        let fullPrompt = preset.buildPrompt(for: trimmedInput)
        let headText = preset.normalizedPrefixText

        let promptIDs = tok.encode(fullPrompt, parseAddedTokens: false)
        let rawIDs = tok.encode(normalizedRaw, parseAddedTokens: false)
        let headIDs = headText.isEmpty ? [] : tok.encode(headText, parseAddedTokens: false)

        guard promptIDs.count + 16 < Self.kvCapacity else {
            let err = QwenTidyError.contextOverflow(promptTokens: promptIDs.count, capacity: Self.kvCapacity)
            DiagnosticsLog.shared.error("tidy", err.localizedDescription)
            throw err
        }

        var calls = 0
        var usedCache = false

        // Exact prefix seam verification (tokens around "\nSpoken:" can merge differently).
        let seamMatches = Self.prefixSeamMatches(promptIDs: promptIDs, headIDs: headIDs)

        var out: [Int] = []
        do {
            if seamMatches {
                if cachedPrefix?.presetID != preset.id || cachedPrefix?.headIDs != headIDs {
                    invalidatePrefixCacheAndReset()
                    DiagnosticsLog.shared.info(
                        "tidy",
                        "Prefix cache miss (preset=\(preset.id), headToks=\(headIDs.count)); prefilling prefix."
                    )
                    let (_, feedCalls) = try await feed(headIDs)
                    calls += feedCalls
                    cachedPrefix = captureSnapshot(presetID: preset.id, headIDs: headIDs)
                } else {
                    usedCache = true
                    DiagnosticsLog.shared.debug(
                        "tidy",
                        "Prefix cache hit (preset=\(preset.id), headToks=\(headIDs.count))."
                    )
                }
                if let snap = cachedPrefix {
                    try restoreSnapshot(snap)
                }
                let suffix = Array(promptIDs[headIDs.count...])
                if !suffix.isEmpty {
                    let (nxt, feedCalls) = try await feed(suffix)
                    lastArg = nxt
                    calls += feedCalls
                }
            } else {
                // Critical: clear cachedPrefix so a later seamMatches call cannot restore stale rec/conv over overwritten KV rows.
                invalidatePrefixCacheAndReset()
                DiagnosticsLog.shared.info(
                    "tidy",
                    "Prefix cache cleared & bypassed (seam mismatch, preset=\(preset.id), headToks=\(headIDs.count), promptToks=\(promptIDs.count))."
                )
                let (nxt, feedCalls) = try await feed(promptIDs)
                lastArg = nxt
                calls += feedCalls
            }

            // Greedy decoding with transcript-suffix draft tree verification (K + D <= 8).
            out = [lastArg]
            var known: [Int] = [lastArg]
            let budget = min(maxNewTokens, max(16, rawIDs.count + 24), Self.kvCapacity - currentPos - Self.chainMax)

            while out.count < budget && currentPos + Self.chainMax <= Self.kvCapacity {
                if out.contains(Self.eosTokenID) {
                    break
                }
                let tailDecoded = tok.decode(Array(out.suffix(8)), skipSpecialTokens: false)
                if tailDecoded.contains(where: { $0.isNewline }) {
                    break
                }
                if Self.hasRunawayRepeat(out) {
                    DiagnosticsLog.shared.warning(
                        "tidy",
                        "Runaway repeat detected at \(out.count) tokens (preset=\(preset.id)); stopping early."
                    )
                    break
                }

                let draftAllowance = min(Self.draftMax, Self.chainMax - known.count)
                let draft = Self.buildDraftCandidates(out: out, rawIds: rawIDs, maxDraft: draftAllowance)
                let preds = try await runTreeStep(known: known, draft: draft)
                calls += 1

                var accepted = 0
                while accepted < draft.count &&
                        preds[accepted] == draft[accepted] &&
                        draft[accepted] != Self.eosTokenID {
                    accepted += 1
                }
                known = Array(draft[..<accepted]) + [preds[accepted]]
                out.append(contentsOf: known)
            }
        } catch {
            invalidatePrefixCacheAndReset()
            DiagnosticsLog.shared.error("tidy", "Tidy failed (preset=\(preset.id), calls=\(calls)): \(error); cleared prefix cache.")
            throw error
        }

        let filteredOut = out.prefix { $0 != Self.eosTokenID }
        let decoded = tok.decode(Array(filteredOut), skipSpecialTokens: true)
        let cleaned = Self.cleanOutputLine(decoded)
        if cleaned.isEmpty {
            DiagnosticsLog.shared.warning(
                "tidy",
                "Empty cleanup output after \(out.count) tokens (preset=\(preset.id)); falling back to normalized raw transcript."
            )
        }
        let final = cleaned.isEmpty ? normalizedRaw : cleaned
        let totalMs = Int(((CFAbsoluteTimeGetCurrent() - t0) * 1000.0).rounded())
        DiagnosticsLog.shared.info(
            "tidy",
            "preset=\(preset.id) inChars=\(trimmedInput.count) outChars=\(final.count) genToks=\(out.count) calls=\(calls) prefixCache=\(usedCache) totalMs=\(totalMs)"
        )

        return TidyResult(
            text: final,
            totalMs: totalMs,
            generatedTokens: out.count,
            calls: calls,
            usedPrefixCache: usedCache
        )
        #else
        _ = maxNewTokens
        throw QwenTidyError.runtimeUnavailable
        #endif
    }

    // MARK: - Private CoreAI Tree & Prefill Execution

    #if canImport(CoreAI) && canImport(IOSurface)
    private func resetState() {
        for i in 0..<recBuffers.count {
            for (_, buf) in recBuffers[i] { buf.zeroFill() }
            for (_, buf) in convBuffers[i] { buf.zeroFill() }
        }
        currentPos = 0
        lastArg = 0
    }

    private func captureSnapshot(presetID: String, headIDs: [Int]) -> PrefixSnapshot {
        let recSnap = recBuffers.map { layerMap in
            layerMap.mapValues { $0.snapshotData() }
        }
        let convSnap = convBuffers.map { layerMap in
            layerMap.mapValues { $0.snapshotData() }
        }
        return PrefixSnapshot(
            presetID: presetID,
            headIDs: headIDs,
            pos: currentPos,
            lastArg: lastArg,
            recData: recSnap,
            convData: convSnap
        )
    }

    private func restoreSnapshot(_ snap: PrefixSnapshot) throws {
        for i in 0..<recBuffers.count {
            for (j, buf) in recBuffers[i] {
                if let data = snap.recData[i][j] {
                    try buf.restore(from: data)
                }
            }
            for (j, buf) in convBuffers[i] {
                if let data = snap.convData[i][j] {
                    try buf.restore(from: data)
                }
            }
        }
        currentPos = snap.pos
        lastArg = snap.lastArg
    }

    private func feed(_ ids: [Int]) async throws -> (lastArgmax: Int, calls: Int) {
        var offset = 0
        var calls = 0
        while offset < ids.count {
            let remaining = ids.count - offset
            if remaining > Self.prefillThreshold {
                let end = min(offset + Self.prefillWidth, ids.count)
                let block = Array(ids[offset..<end])
                lastArg = try await runPrefill(block)
                calls += 2
                offset = end
            } else {
                let end = min(offset + Self.chainMax, ids.count)
                let block = Array(ids[offset..<end])
                let nodes = block.enumerated().map { TreeNode(token: $1, parent: $0 - 1) }
                let preds = try await runTreeNodes(nodes, commit: block.count)
                lastArg = preds[block.count - 1]
                calls += 1
                offset = end
            }
        }
        return (lastArg, calls)
    }

    private func runTreeStep(known: [Int], draft: [Int]) async throws -> [Int] {
        let combined = known + draft
        let nodes = combined.enumerated().map { TreeNode(token: $1, parent: $0 - 1) }
        let allArgmax = try await runTreeNodes(nodes, commit: known.count)
        let k = known.count
        return Array(allArgmax[(k - 1)..<(k + draft.count)])
    }

    private func runTreeNodes(_ nodes: [TreeNode], commit: Int) async throws -> [Int] {
        let n = nodes.count
        let width = n <= 2 ? 2 : 8
        guard let entry = treeEntries[width],
              let emb = embedMatrix else {
            throw QwenTidyError.notLoaded
        }
        guard n > 0, n <= width else {
            throw QwenTidyError.bufferLayoutMismatch("Tree node count \(n) exceeds entry width \(width).")
        }

        let controls = TreeControlTensors.build(nodes: nodes, width: width, commit: commit)
        let tokenIDs = nodes.map { $0.token }
        let flatEmb = try emb.copyRowsUInt16(indices: tokenIDs)
        writeInputX(flatEmb: flatEmb, count: n, width: width, into: entry.x)

        var positions = [Int](repeating: 0, count: width)
        for i in 0..<n {
            positions[i] = currentPos + controls.depths[i]
        }
        let (cosBits, sinBits) = Self.buildRoPETables(positions: positions)
        writeMatrix2D(cosBits, rows: width, cols: Self.rotDim, into: entry.cos)
        writeMatrix2D(sinBits, rows: width, cols: Self.rotDim, into: entry.sin)
        let maskBits = Self.buildMask(position: currentPos)
        for maskBuf in entry.maskTargets {
            writeMask1D(maskBits, into: maskBuf)
        }

        writeMatrix2D(controls.anc, rows: width, cols: width, into: entry.anc)
        writeTensor3D(controls.tsel, d0: Self.convRows, d1: width, d2: width + Self.convRows, into: entry.tsel)
        writeVector1D(controls.cmask, axis: 1, into: entry.cmask)
        writeVector1D(controls.clast, axis: 1, into: entry.clast)

        for (i, bind) in entry.chunkBindings.enumerated() {
            try await bind.run()
            if let copyDst = entry.chunkToNextCopy[i] {
                copyHiddenTensor(source: entry.chunkOutputsY[i], destination: copyDst, count: n)
            }
        }
        if entry.needsCopyChunkToHead {
            copyHiddenTensor(source: entry.lastChunkY, destination: entry.headInputX, count: n)
        }
        try await entry.headBinding.run()

        // Fast argmax over all n rows using pm.
        var predictions = [Int](repeating: 0, count: n)
        for r in 0..<n {
            predictions[r] = try fastArgmax(pmBuffer: entry.pm, logitsBuffer: entry.logits, row: r)
        }

        // Commit state updates for rows 0..<commit.
        if commit > 0 {
            for (i, layout) in chunkLayouts.enumerated() {
                for j in layout.gdnLayers {
                    if let srcRec = entry.recOut[i][j], let dstRec = recBuffers[i][j] {
                        try copyMatchingTensor(from: srcRec, to: dstRec)
                    }
                    if let srcRows = entry.rowsOut[i][j], let dstConv = convBuffers[i][j] {
                        // rows = [old_conv(3); new_rows(T)], so last 3 rows after commit are rows[commit ..< commit + 3].
                        copyConvWindow(from: srcRows, rowOffset: commit, to: dstConv)
                    }
                }
                for j in layout.attLayers {
                    if let kv = kvBuffers[i][j] {
                        if let kn = entry.kNew[i][j] {
                            copyKVCommit(from: kn, to: kv.k, destStart: currentPos, count: commit)
                        }
                        if let vn = entry.vNew[i][j] {
                            copyKVCommit(from: vn, to: kv.v, destStart: currentPos, count: commit)
                        }
                    }
                }
            }
            currentPos += commit
            lastArg = predictions[commit - 1]
        }

        return predictions
    }

    private func runPrefill(_ ids: [Int]) async throws -> Int {
        guard let entry = prefillEntry,
              let emb = embedMatrix,
              let hX = headOnlyX,
              let hBind = headOnlyBinding,
              let hPM = headOnlyPM,
              let hLogits = headOnlyLogits else {
            throw QwenTidyError.notLoaded
        }

        let n = ids.count
        let TP = entry.width
        guard n > 0, n <= TP else {
            throw QwenTidyError.bufferLayoutMismatch("Prefill block length \(n) out of range 1...\(TP).")
        }

        let flatEmb = try emb.copyRowsUInt16(indices: ids)
        writeInputX(flatEmb: flatEmb, count: n, width: TP, into: entry.x)

        var positions = [Int](repeating: 0, count: TP)
        let lastValidPos = currentPos + n - 1
        for t in 0..<TP {
            positions[t] = min(currentPos + t, lastValidPos)
        }
        let (cosBits, sinBits) = Self.buildRoPETables(positions: positions)
        writeMatrix2D(cosBits, rows: TP, cols: Self.rotDim, into: entry.cos)
        writeMatrix2D(sinBits, rows: TP, cols: Self.rotDim, into: entry.sin)
        let maskBits = Self.buildMask(position: currentPos)
        for maskBuf in entry.maskTargets {
            writeMask1D(maskBits, into: maskBuf)
        }

        let (validBits, selOutBits) = Self.buildPrefillControls(n: n, width: TP)
        writeVector1D(validBits, axis: 1, into: entry.valid)
        writeMatrix2D(selOutBits, rows: Self.convRows, cols: TP + Self.convRows, into: entry.selOut)

        for (i, bind) in entry.chunkBindings.enumerated() {
            try await bind.run()
            if let copyDst = entry.chunkToNextCopy[i] {
                copyHiddenTensor(source: entry.chunkOutputsY[i], destination: copyDst, count: n)
            }
        }

        // Copy final valid row y[0, :, 0, n - 1] into row 0 of head.t2's x buffer.
        copySingleHiddenRow(from: entry.lastChunkY, sourceTime: n - 1, to: hX, destTime: 0)
        try await hBind.run()

        // Validate logits BEFORE committing prefilled state updates.
        let nextToken = try fastArgmax(pmBuffer: hPM, logitsBuffer: hLogits, row: 0)

        // Commit all n prefilled rows.
        for (i, layout) in chunkLayouts.enumerated() {
            for j in layout.gdnLayers {
                if let srcRec = entry.recOut[i][j], let dstRec = recBuffers[i][j] {
                    try copyMatchingTensor(from: srcRec, to: dstRec)
                }
                if let srcConv = entry.convNew[i][j], let dstConv = convBuffers[i][j] {
                    try copyMatchingTensor(from: srcConv, to: dstConv)
                }
            }
            for j in layout.attLayers {
                if let kv = kvBuffers[i][j] {
                    if let kn = entry.kNew[i][j] {
                        copyKVCommit(from: kn, to: kv.k, destStart: currentPos, count: n)
                    }
                    if let vn = entry.vNew[i][j] {
                        copyKVCommit(from: vn, to: kv.v, destStart: currentPos, count: n)
                    }
                }
            }
        }
        currentPos += n
        return nextToken
    }

    // MARK: - Stride-Aware IOSurface Helpers

    private func writeInputX(flatEmb: [UInt16], count n: Int, width: Int, into buf: IOSurfaceBuffer) {
        let sD = buf.strides[1]
        let sT = buf.strides[3]
        buf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            memset(base, 0, raw.count)
            let ptr = base.assumingMemoryBound(to: UInt16.self)
            flatEmb.withUnsafeBufferPointer { src in
                guard let sBase = src.baseAddress else { return }
                let limit = min(n, width)
                for t in 0..<limit {
                    let sRow = t * Self.hiddenDim
                    let tOff = t * sT
                    for d in 0..<Self.hiddenDim {
                        ptr[d * sD + tOff] = sBase[sRow + d]
                    }
                }
            }
        }
    }

    private func writeMatrix2D(_ src: [UInt16], rows: Int, cols: Int, into buf: IOSurfaceBuffer) {
        let s0 = buf.strides[0]
        let s1 = buf.strides[1]
        buf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt16.self) else { return }
            src.withUnsafeBufferPointer { srcBuf in
                guard let sBase = srcBuf.baseAddress else { return }
                for r in 0..<rows {
                    let dOff = r * s0
                    let srcOff = r * cols
                    if s1 == 1 {
                        memcpy(base.advanced(by: dOff), sBase.advanced(by: srcOff), cols * MemoryLayout<UInt16>.stride)
                    } else {
                        for c in 0..<cols {
                            base[dOff + c * s1] = sBase[srcOff + c]
                        }
                    }
                }
            }
        }
    }

    private func writeTensor3D(_ src: [UInt16], d0: Int, d1: Int, d2: Int, into buf: IOSurfaceBuffer) {
        let s0 = buf.strides[0]
        let s1 = buf.strides[1]
        let s2 = buf.strides[2]
        buf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt16.self) else { return }
            src.withUnsafeBufferPointer { srcBuf in
                guard let sBase = srcBuf.baseAddress else { return }
                for i in 0..<d0 {
                    for j in 0..<d1 {
                        let dOff = i * s0 + j * s1
                        let srcOff = (i * d1 + j) * d2
                        if s2 == 1 {
                            memcpy(base.advanced(by: dOff), sBase.advanced(by: srcOff), d2 * MemoryLayout<UInt16>.stride)
                        } else {
                            for k in 0..<d2 {
                                base[dOff + k * s2] = sBase[srcOff + k]
                            }
                        }
                    }
                }
            }
        }
    }

    private func writeVector1D(_ src: [UInt16], axis: Int, into buf: IOSurfaceBuffer) {
        let strideStep = buf.strides[axis]
        buf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            memset(base, 0, raw.count)
            let ptr = base.assumingMemoryBound(to: UInt16.self)
            for i in 0..<src.count {
                ptr[i * strideStep] = src[i]
            }
        }
    }

    private func writeMask1D(_ src: [UInt16], into buf: IOSurfaceBuffer) {
        let sCol = buf.strides[buf.strides.count - 1]
        buf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt16.self) else { return }
            if sCol == 1 {
                src.withUnsafeBufferPointer { s in
                    guard let sBase = s.baseAddress else { return }
                    memcpy(base, sBase, src.count * MemoryLayout<UInt16>.stride)
                }
            } else {
                for i in 0..<src.count {
                    base[i * sCol] = src[i]
                }
            }
        }
    }

    private func copyMatchingTensor(from src: IOSurfaceBuffer, to dst: IOSurfaceBuffer) throws {
        if src.strides == dst.strides && src.shape == dst.shape {
            try dst.copyContents(from: src)
            return
        }
        guard src.shape == dst.shape else {
            throw QwenTidyError.bufferLayoutMismatch("Shape mismatch copying \(src.shape) -> \(dst.shape).")
        }
        let shape = src.shape
        let sSt = src.strides
        let dSt = dst.strides
        src.withUnsafeBytes { sRaw in
            dst.withUnsafeMutableBytes { dRaw in
                guard let sBase = sRaw.baseAddress?.assumingMemoryBound(to: UInt16.self),
                      let dBase = dRaw.baseAddress?.assumingMemoryBound(to: UInt16.self) else {
                    return
                }
                if shape.count == 2 {
                    for i in 0..<shape[0] {
                        let sRow = i * sSt[0]
                        let dRow = i * dSt[0]
                        if sSt[1] == 1 && dSt[1] == 1 {
                            memcpy(dBase.advanced(by: dRow), sBase.advanced(by: sRow), shape[1] * MemoryLayout<UInt16>.stride)
                        } else {
                            for j in 0..<shape[1] {
                                dBase[dRow + j * dSt[1]] = sBase[sRow + j * sSt[1]]
                            }
                        }
                    }
                } else if shape.count == 3 {
                    for i in 0..<shape[0] {
                        for j in 0..<shape[1] {
                            let sRow = i * sSt[0] + j * sSt[1]
                            let dRow = i * dSt[0] + j * dSt[1]
                            if sSt[2] == 1 && dSt[2] == 1 {
                                memcpy(dBase.advanced(by: dRow), sBase.advanced(by: sRow), shape[2] * MemoryLayout<UInt16>.stride)
                            } else {
                                for k in 0..<shape[2] {
                                    dBase[dRow + k * dSt[2]] = sBase[sRow + k * sSt[2]]
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func copyConvWindow(from rows: IOSurfaceBuffer, rowOffset: Int, to dstConv: IOSurfaceBuffer) {
        let sR = rows.strides[0]
        let sC = rows.strides[1]
        let dR = dstConv.strides[0]
        let dC = dstConv.strides[1]
        let width = dstConv.shape[1]
        let rowBytes = width * MemoryLayout<UInt16>.stride

        rows.withUnsafeBytes { sRaw in
            dstConv.withUnsafeMutableBytes { dRaw in
                guard let sBase = sRaw.baseAddress?.assumingMemoryBound(to: UInt16.self),
                      let dBase = dRaw.baseAddress?.assumingMemoryBound(to: UInt16.self) else {
                    return
                }
                for r in 0..<Self.convRows {
                    let sOff = (rowOffset + r) * sR
                    let dOff = r * dR
                    if sC == 1 && dC == 1 {
                        memcpy(dBase.advanced(by: dOff), sBase.advanced(by: sOff), rowBytes)
                    } else {
                        for c in 0..<width {
                            dBase[dOff + c * dC] = sBase[sOff + c * sC]
                        }
                    }
                }
            }
        }
    }

    private func copyKVCommit(
        from src: IOSurfaceBuffer,
        to dst: IOSurfaceBuffer,
        destStart: Int,
        count n: Int
    ) {
        let w = min(n, Self.kvCapacity - destStart)
        guard w > 0 else { return }
        let s0 = src.strides[0], s1 = src.strides[1], s2 = src.strides[2]
        let d0 = dst.strides[0], d1 = dst.strides[1], d2 = dst.strides[2]
        let width = dst.shape[2]
        let rowBytes = width * MemoryLayout<UInt16>.stride

        src.withUnsafeBytes { sRaw in
            dst.withUnsafeMutableBytes { dRaw in
                guard let sBase = sRaw.baseAddress?.assumingMemoryBound(to: UInt16.self),
                      let dBase = dRaw.baseAddress?.assumingMemoryBound(to: UInt16.self) else {
                    return
                }
                for kv in 0..<Self.numKVHeads {
                    for r in 0..<w {
                        let sOff = kv * s0 + r * s1
                        let dOff = kv * d0 + (destStart + r) * d1
                        if s2 == 1 && d2 == 1 {
                            memcpy(dBase.advanced(by: dOff), sBase.advanced(by: sOff), rowBytes)
                        } else {
                            for d in 0..<width {
                                dBase[dOff + d * d2] = sBase[sOff + d * s2]
                            }
                        }
                    }
                }
            }
        }
    }

    private func copyHiddenTensor(source: IOSurfaceBuffer, destination: IOSurfaceBuffer, count n: Int) {
        let sD = source.strides[1], sT = source.strides[3]
        let dD = destination.strides[1], dT = destination.strides[3]
        source.withUnsafeBytes { sRaw in
            destination.withUnsafeMutableBytes { dRaw in
                guard let sBase = sRaw.baseAddress?.assumingMemoryBound(to: UInt16.self),
                      let dBase = dRaw.baseAddress?.assumingMemoryBound(to: UInt16.self) else {
                    return
                }
                memset(dBase, 0, dRaw.count)
                for t in 0..<n {
                    let sOff = t * sT
                    let dOff = t * dT
                    for d in 0..<Self.hiddenDim {
                        dBase[d * dD + dOff] = sBase[d * sD + sOff]
                    }
                }
            }
        }
    }

    private func copySingleHiddenRow(
        from source: IOSurfaceBuffer,
        sourceTime: Int,
        to destination: IOSurfaceBuffer,
        destTime: Int
    ) {
        let sD = source.strides[1], sT = source.strides[3]
        let dD = destination.strides[1], dT = destination.strides[3]
        source.withUnsafeBytes { sRaw in
            destination.withUnsafeMutableBytes { dRaw in
                guard let sBase = sRaw.baseAddress?.assumingMemoryBound(to: UInt16.self),
                      let dBase = dRaw.baseAddress?.assumingMemoryBound(to: UInt16.self) else {
                    return
                }
                memset(dBase, 0, dRaw.count)
                let sOff = sourceTime * sT
                let dOff = destTime * dT
                for d in 0..<Self.hiddenDim {
                    dBase[d * dD + dOff] = sBase[d * sD + sOff]
                }
            }
        }
    }

    private func fastArgmax(
        pmBuffer: IOSurfaceBuffer,
        logitsBuffer: IOSurfaceBuffer,
        row r: Int
    ) throws -> Int {
        let pmSR = pmBuffer.strides[0]
        let pmSP = pmBuffer.strides[1]
        let numParts = pmBuffer.shape[1]

        var bestPart: Int?
        var bestPartMax: Float = -.greatestFiniteMagnitude
        var nonFinitePM = 0
        pmBuffer.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt16.self) else { return }
            let rowOff = r * pmSR
            for p in 0..<numParts {
                let val = Float16Codec.decode(ptr[rowOff + p * pmSP])
                guard val.isFinite else {
                    nonFinitePM += 1
                    continue
                }
                if val > bestPartMax {
                    bestPartMax = val
                    bestPart = p
                }
            }
        }
        if nonFinitePM > 0 {
            DiagnosticsLog.shared.warning("tidy", "Non-finite pm values (\(nonFinitePM)/\(numParts)) at row \(r).")
        }
        guard let chosenPart = bestPart else {
            let detail = "All \(numParts) partition maxima non-finite at row \(r)."
            DiagnosticsLog.shared.warning("tidy", detail)
            throw QwenTidyError.nonFiniteLogits(detail)
        }

        let lgSR = logitsBuffer.strides[0]
        let lgSV = logitsBuffer.strides[1]
        let vocabCount = logitsBuffer.shape[1]
        let pWidth = vocabCount / max(1, numParts)
        let start = min(chosenPart * pWidth, max(0, vocabCount - 1))
        let end = min(vocabCount, start + pWidth)

        var bestIdx: Int?
        var bestVal: Float = -.greatestFiniteMagnitude
        var nonFiniteLogits = 0
        logitsBuffer.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt16.self) else { return }
            let rowOff = r * lgSR
            for v in start..<end {
                let val = Float16Codec.decode(ptr[rowOff + v * lgSV])
                guard val.isFinite else {
                    nonFiniteLogits += 1
                    continue
                }
                if val > bestVal {
                    bestVal = val
                    bestIdx = v
                }
            }
        }
        if nonFiniteLogits > 0 {
            DiagnosticsLog.shared.warning(
                "tidy",
                "Non-finite logits (\(nonFiniteLogits)/\(end - start)) in part \(chosenPart) at row \(r)."
            )
        }
        guard let chosenIdx = bestIdx else {
            let detail = "All logits non-finite in part \(chosenPart) [\(start)..<\(end)] at row \(r)."
            DiagnosticsLog.shared.warning("tidy", detail)
            throw QwenTidyError.nonFiniteLogits(detail)
        }
        return chosenIdx
    }
    #endif
}
