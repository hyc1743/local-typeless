import Foundation
import LocalTypelessIPC

/// Errors thrown while loading Qwen BPE tokenizer files.
public enum QwenTokenizerError: Error, LocalizedError, Sendable {
    case missingTokenizerFiles(String)
    case invalidFormat(String)

    public var errorDescription: String? {
        switch self {
        case .missingTokenizerFiles(let path):
            return "No supported tokenizer files (tokenizer.json or vocab.json + merges.txt) found at \(path)."
        case .invalidFormat(let message):
            return "Invalid tokenizer format: \(message)"
        }
    }
}

/// Pure-Swift byte-level BPE tokenizer compatible with both Qwen3.5-0.8B (`tokenizer.json`)
/// and Qwen3-ASR-1.7B (`vocab.json` + `merges.txt` + optional `tokenizer_config.json`).
///
/// Thread-safe via internal lock guarding the piece-level BPE cache.
public final class QwenBPETokenizer: @unchecked Sendable {
    private struct TokenPair: Hashable {
        let left: String
        let right: String
    }

    /// Exact Qwen2 / Qwen3 / Qwen3.5 pre-tokenizer regex pattern (includes `\p{M}` combining marks; ICU-compatible).
    private static let preTokenizerPattern =
        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    private static let maxCacheEntries = 65_536

    private let vocab: [String: Int]
    private let idToTokenString: [Int: String]
    private let mergeRanks: [TokenPair: Int]
    private let addedTokensByFirstScalar: [UnicodeScalar: [(token: String, id: Int)]]
    private let addedTokenStringsByID: [Int: String]
    public let specialTokenIDs: Set<Int>
    private let preTokenizerRegex: NSRegularExpression

    private let cacheLock = NSLock()
    private var bpeCache: [String: [Int]] = [:]

    public var vocabSize: Int {
        max(vocab.count, (idToTokenString.keys.max() ?? -1) + 1)
    }

    // MARK: - Initializers

    /// Direct initializer for programmatic construction and unit testing.
    public init(
        vocab: [String: Int],
        merges: [(String, String)],
        specialTokens: [String: Int] = [:],
        addedTokens: [String: Int] = [:]
    ) {
        self.vocab = vocab
        var reverse: [Int: String] = [:]
        reverse.reserveCapacity(vocab.count + specialTokens.count + addedTokens.count)
        for (token, id) in vocab {
            reverse[id] = token
        }

        var ranks: [TokenPair: Int] = [:]
        ranks.reserveCapacity(merges.count)
        for (index, pair) in merges.enumerated() {
            let key = TokenPair(left: pair.0, right: pair.1)
            if ranks[key] == nil {
                ranks[key] = index
            }
        }
        self.mergeRanks = ranks

        var specialIDs = Set<Int>()
        var addedByID: [Int: String] = [:]
        var allAdded: [String: Int] = [:]

        for (content, id) in addedTokens where !content.isEmpty {
            allAdded[content] = id
            addedByID[id] = content
            reverse[id] = content
        }
        for (content, id) in specialTokens where !content.isEmpty {
            allAdded[content] = id
            addedByID[id] = content
            reverse[id] = content
            specialIDs.insert(id)
        }

        self.idToTokenString = reverse
        self.addedTokenStringsByID = addedByID
        self.specialTokenIDs = specialIDs

        var buckets: [UnicodeScalar: [(token: String, id: Int)]] = [:]
        for (token, id) in allAdded {
            guard let first = token.unicodeScalars.first else { continue }
            buckets[first, default: []].append((token: token, id: id))
        }
        for key in buckets.keys {
            buckets[key]?.sort { $0.token.unicodeScalars.count > $1.token.unicodeScalars.count }
        }
        self.addedTokensByFirstScalar = buckets

        do {
            self.preTokenizerRegex = try NSRegularExpression(pattern: Self.preTokenizerPattern, options: [])
        } catch {
            preconditionFailure("Failed to compile Qwen pre-tokenizer regex: \(error)")
        }
    }

    /// Loads tokenizer from a model directory (prefers `tokenizer.json`, falls back to `vocab.json` + `merges.txt`).
    public convenience init(modelDirectory: URL) throws {
        let fm = FileManager.default
        let tokenizerJSON = modelDirectory.appendingPathComponent("tokenizer.json")
        if fm.fileExists(atPath: tokenizerJSON.path) {
            try self.init(tokenizerJSONURL: tokenizerJSON)
            return
        }

        let vocabJSON = modelDirectory.appendingPathComponent("vocab.json")
        let mergesTXT = modelDirectory.appendingPathComponent("merges.txt")
        if fm.fileExists(atPath: vocabJSON.path), fm.fileExists(atPath: mergesTXT.path) {
            let configURL = modelDirectory.appendingPathComponent("tokenizer_config.json")
            let optionalConfig = fm.fileExists(atPath: configURL.path) ? configURL : nil
            try self.init(vocabJSONURL: vocabJSON, mergesTXTURL: mergesTXT, tokenizerConfigURL: optionalConfig)
            return
        }

        throw QwenTokenizerError.missingTokenizerFiles(modelDirectory.path)
    }

    /// Loads a Hugging Face `tokenizer.json` file (supports both `"a b"` string and `["a", "b"]` array merge entries).
    public convenience init(tokenizerJSONURL: URL) throws {
        let data = try Data(contentsOf: tokenizerJSONURL)
        let parsed = try Self.parseTokenizerJSON(data: data)
        self.init(
            vocab: parsed.vocab,
            merges: parsed.merges,
            specialTokens: parsed.specialTokens,
            addedTokens: parsed.addedTokens
        )
    }

    /// Loads `vocab.json` + `merges.txt` (and optional `tokenizer_config.json` for `added_tokens_decoder`).
    public convenience init(vocabJSONURL: URL, mergesTXTURL: URL, tokenizerConfigURL: URL? = nil) throws {
        let vocabData = try Data(contentsOf: vocabJSONURL)
        let vocab = try JSONDecoder().decode([String: Int].self, from: vocabData)

        let mergesText = try String(contentsOf: mergesTXTURL, encoding: .utf8)
        let merges = Self.parseMergesTXT(mergesText)

        var specialTokens: [String: Int] = [:]
        var addedTokens: [String: Int] = [:]
        if let configURL = tokenizerConfigURL {
            do {
                let configData = try Data(contentsOf: configURL)
                let decoded = Self.parseTokenizerConfigAddedTokens(data: configData)
                specialTokens = decoded.specialTokens
                addedTokens = decoded.addedTokens
            } catch {
                DiagnosticsLog.shared.warning(
                    "tokenizer",
                    "Failed to read tokenizer_config.json at \(configURL.lastPathComponent): \(error.localizedDescription)"
                )
            }
        }

        self.init(
            vocab: vocab,
            merges: merges,
            specialTokens: specialTokens,
            addedTokens: addedTokens
        )
    }

    // MARK: - Lookup

    public func tokenToID(_ token: String) -> Int? {
        if let id = vocab[token] { return id }
        if let first = token.unicodeScalars.first,
           let candidates = addedTokensByFirstScalar[first] {
            for candidate in candidates where candidate.token == token {
                return candidate.id
            }
        }
        return nil
    }

    public func idToToken(_ id: Int) -> String? {
        idToTokenString[id]
    }

    // MARK: - Encode / Decode

    /// Encodes text into token IDs (matching added/special tokens prior to NFC normalization & regex pre-tokenization).
    public func encode(_ text: String) -> [Int] {
        encode(text, parseAddedTokens: true)
    }

    /// Encodes text into token IDs, optionally bypassing inline matching of added/special tokens.
    public func encode(_ text: String, parseAddedTokens: Bool) -> [Int] {
        guard !text.isEmpty else { return [] }

        if !parseAddedTokens || addedTokensByFirstScalar.isEmpty {
            return encodeNormalSegment(text)
        }

        var output: [Int] = []
        var buffer = String.UnicodeScalarView()
        let scalars = text.unicodeScalars
        var index = scalars.startIndex

        while index < scalars.endIndex {
            let scalar = scalars[index]
            if let candidates = addedTokensByFirstScalar[scalar],
               let matched = matchAddedToken(in: scalars, at: index, candidates: candidates) {
                if !buffer.isEmpty {
                    output.append(contentsOf: encodeNormalSegment(String(buffer)))
                    buffer.removeAll(keepingCapacity: true)
                }
                output.append(matched.id)
                index = scalars.index(index, offsetBy: matched.token.unicodeScalars.count)
            } else {
                buffer.append(scalar)
                index = scalars.index(after: index)
            }
        }

        if !buffer.isEmpty {
            output.append(contentsOf: encodeNormalSegment(String(buffer)))
        }
        return output
    }

    /// Decodes a sequence of token IDs into a UTF-8 string, keeping multi-byte characters intact across token boundaries.
    public func decode(_ ids: [Int], skipSpecialTokens: Bool = true) -> String {
        guard !ids.isEmpty else { return "" }

        var result = ""
        var byteBuffer: [UInt8] = []
        byteBuffer.reserveCapacity(ids.count * 2)

        for id in ids {
            if skipSpecialTokens && specialTokenIDs.contains(id) {
                continue
            }
            if let added = addedTokenStringsByID[id] {
                if !byteBuffer.isEmpty {
                    result.append(String(decoding: byteBuffer, as: UTF8.self))
                    byteBuffer.removeAll(keepingCapacity: true)
                }
                result.append(added)
            } else if let tokenStr = idToTokenString[id] {
                byteBuffer.append(contentsOf: GPT2ByteAlphabet.decode(tokenStr))
            }
        }

        if !byteBuffer.isEmpty {
            result.append(String(decoding: byteBuffer, as: UTF8.self))
        }
        return result
    }

    /// Decodes a single token ID to raw UTF-8 bytes so incremental streaming can buffer partial multi-byte characters.
    public func decodeSingleToken(_ id: Int) -> Data {
        if let added = addedTokenStringsByID[id] {
            return Data(added.utf8)
        }
        guard let tokenStr = idToTokenString[id] else {
            return Data()
        }
        return GPT2ByteAlphabet.decodeData(tokenStr)
    }

    // MARK: - Private BPE

    private func encodeNormalSegment(_ rawSegment: String) -> [Int] {
        // Apply NFC normalization matching Qwen's tokenizer pipeline.
        let normalized = rawSegment.precomposedStringWithCanonicalMapping
        guard !normalized.isEmpty else { return [] }

        var ids: [Int] = []
        let fullRange = NSRange(normalized.startIndex..., in: normalized)
        let matches = preTokenizerRegex.matches(in: normalized, options: [], range: fullRange)
        for match in matches {
            guard let range = Range(match.range, in: normalized) else { continue }
            let piece = String(normalized[range])
            ids.append(contentsOf: encodePiece(piece))
        }
        return ids
    }

    private func encodePiece(_ piece: String) -> [Int] {
        cacheLock.lock()
        if let cached = bpeCache[piece] {
            cacheLock.unlock()
            return cached
        }
        cacheLock.unlock()

        let result = runBPE(on: piece)

        cacheLock.lock()
        if bpeCache.count >= Self.maxCacheEntries {
            bpeCache.removeAll(keepingCapacity: true)
        }
        bpeCache[piece] = result
        cacheLock.unlock()

        return result
    }

    private func runBPE(on piece: String) -> [Int] {
        let bytes = Array(piece.utf8)
        guard !bytes.isEmpty else { return [] }

        var symbols = bytes.map { GPT2ByteAlphabet.byteToString[Int($0)] }
        if symbols.count == 1 {
            return vocab[symbols[0]].map { [$0] } ?? []
        }

        while symbols.count > 1 {
            var bestRank = Int.max
            var bestPair: TokenPair?

            for i in 0..<(symbols.count - 1) {
                let pair = TokenPair(left: symbols[i], right: symbols[i + 1])
                if let rank = mergeRanks[pair], rank < bestRank {
                    bestRank = rank
                    bestPair = pair
                }
            }

            guard let pairToMerge = bestPair else { break }
            let merged = pairToMerge.left + pairToMerge.right

            var next: [String] = []
            next.reserveCapacity(symbols.count)
            var i = 0
            while i < symbols.count {
                if i + 1 < symbols.count && symbols[i] == pairToMerge.left && symbols[i + 1] == pairToMerge.right {
                    next.append(merged)
                    i += 2
                } else {
                    next.append(symbols[i])
                    i += 1
                }
            }
            symbols = next
        }

        var ids: [Int] = []
        ids.reserveCapacity(symbols.count)
        for symbol in symbols {
            if let id = vocab[symbol] {
                ids.append(id)
            } else {
                // Defensive byte-level fallback if a merged symbol is missing from vocab.
                for scalar in symbol.unicodeScalars {
                    if let id = vocab[String(scalar)] {
                        ids.append(id)
                    }
                }
            }
        }
        return ids
    }

    private func matchAddedToken(
        in scalars: String.UnicodeScalarView,
        at start: String.UnicodeScalarView.Index,
        candidates: [(token: String, id: Int)]
    ) -> (token: String, id: Int)? {
        for candidate in candidates {
            let tokenScalars = candidate.token.unicodeScalars
            var i = start
            var j = tokenScalars.startIndex
            var matched = true
            while j < tokenScalars.endIndex {
                if i == scalars.endIndex || scalars[i] != tokenScalars[j] {
                    matched = false
                    break
                }
                i = scalars.index(after: i)
                j = tokenScalars.index(after: j)
            }
            if matched {
                return candidate
            }
        }
        return nil
    }

    // MARK: - File Parsers

    private struct RawTokenizerJSON: Decodable {
        struct ModelSection: Decodable {
            let vocab: [String: Int]
            let merges: [MergeEntry]
        }

        struct AddedTokenEntry: Decodable {
            let id: Int
            let content: String
            let special: Bool?
        }

        enum MergeEntry: Decodable {
            case pair(String, String)

            init(from decoder: Decoder) throws {
                if let single = try? decoder.singleValueContainer().decode(String.self) {
                    let parts = single.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: false)
                    guard parts.count == 2 else {
                        throw QwenTokenizerError.invalidFormat("Invalid merge string entry: '\(single)'")
                    }
                    self = .pair(String(parts[0]), String(parts[1]))
                    return
                }
                let array = try decoder.singleValueContainer().decode([String].self)
                guard array.count == 2 else {
                    throw QwenTokenizerError.invalidFormat("Invalid merge array entry with \(array.count) elements.")
                }
                self = .pair(array[0], array[1])
            }
        }

        let model: ModelSection
        let added_tokens: [AddedTokenEntry]?
    }

    private static func parseTokenizerJSON(data: Data) throws -> (
        vocab: [String: Int],
        merges: [(String, String)],
        specialTokens: [String: Int],
        addedTokens: [String: Int]
    ) {
        let decoded = try JSONDecoder().decode(RawTokenizerJSON.self, from: data)
        var merges: [(String, String)] = []
        merges.reserveCapacity(decoded.model.merges.count)
        for entry in decoded.model.merges {
            switch entry {
            case .pair(let a, let b):
                merges.append((a, b))
            }
        }

        var specialTokens: [String: Int] = [:]
        var addedTokens: [String: Int] = [:]
        if let list = decoded.added_tokens {
            for item in list {
                if item.special == true {
                    specialTokens[item.content] = item.id
                } else {
                    addedTokens[item.content] = item.id
                }
            }
        }
        return (decoded.model.vocab, merges, specialTokens, addedTokens)
    }

    private static func parseMergesTXT(_ text: String) -> [(String, String)] {
        var merges: [(String, String)] = []
        text.enumerateLines { line, _ in
            guard !line.isEmpty, !line.hasPrefix("#") else { return }
            let parts = line.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2 else { return }
            merges.append((String(parts[0]), String(parts[1])))
        }
        return merges
    }

    private struct RawTokenizerConfig: Decodable {
        struct DecoderToken: Decodable {
            let content: String
            let special: Bool?
        }

        let added_tokens_decoder: [String: DecoderToken]?
    }

    private static func parseTokenizerConfigAddedTokens(data: Data) -> (
        specialTokens: [String: Int],
        addedTokens: [String: Int]
    ) {
        let decoded: RawTokenizerConfig
        do {
            decoded = try JSONDecoder().decode(RawTokenizerConfig.self, from: data)
        } catch {
            DiagnosticsLog.shared.warning(
                "tokenizer",
                "Failed to decode tokenizer_config.json added_tokens_decoder: \(error.localizedDescription)"
            )
            return ([:], [:])
        }
        guard let table = decoded.added_tokens_decoder else {
            return ([:], [:])
        }
        var specialTokens: [String: Int] = [:]
        var addedTokens: [String: Int] = [:]
        for (idStr, entry) in table {
            guard let id = Int(idStr) else { continue }
            if entry.special == true {
                specialTokens[entry.content] = id
            } else {
                addedTokens[entry.content] = id
            }
        }
        return (specialTokens, addedTokens)
    }
}
