// SPDX-License-Identifier: Apache-2.0

import Foundation
import XCTest
@testable import LocalTypelessEngine
import LocalTypelessIPC

final class EngineTests: XCTestCase {
    // MARK: - Helpers

    private func makeNumPyHeaderBytes(
        major: UInt8,
        minor: UInt8 = 0,
        dict: String
    ) -> Data {
        var bytes: [UInt8] = [0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, major, minor]
        let encoding: String.Encoding = major >= 3 ? .utf8 : .isoLatin1
        var payload = Array((dict + "\n").data(using: encoding)!)
        // Pad to 16-byte boundary like numpy.lib.format.
        let prefixSize = major == 1 ? 10 : 12
        let rem = (prefixSize + payload.count) % 16
        if rem != 0 {
            let spaces = 16 - rem
            payload.insert(contentsOf: [UInt8](repeating: 0x20, count: spaces), at: payload.count - 1)
        }
        if major == 1 {
            let len = UInt16(payload.count)
            bytes.append(UInt8(len & 0xFF))
            bytes.append(UInt8((len >> 8) & 0xFF))
        } else {
            let len = UInt32(payload.count)
            bytes.append(UInt8(len & 0xFF))
            bytes.append(UInt8((len >> 8) & 0xFF))
            bytes.append(UInt8((len >> 16) & 0xFF))
            bytes.append(UInt8((len >> 24) & 0xFF))
        }
        bytes.append(contentsOf: payload)
        return Data(bytes)
    }

    private func makeTempFile(name: String, data: Data) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("LocalTypelessEngineTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let fileURL = dir.appendingPathComponent(name)
        try data.write(to: fileURL)
        return fileURL
    }

    // MARK: - Float16Codec & Version Guard Tests

    func testFloat16CodecKnownBitPatterns() {
        XCTAssertEqual(Float16Codec.encode(0.0), Float16Codec.zeroBits)
        XCTAssertEqual(Float16Codec.encode(1.0), Float16Codec.oneBits)
        XCTAssertEqual(Float16Codec.encode(-10_000.0), Float16Codec.neg10000Bits)
        XCTAssertEqual(Float16Codec.encode(-30_000.0), Float16Codec.neg30000Bits)

        XCTAssertEqual(Float16Codec.decode(Float16Codec.zeroBits), 0.0)
        XCTAssertEqual(Float16Codec.decode(Float16Codec.oneBits), 1.0)
        XCTAssertEqual(Float16Codec.decode(Float16Codec.neg10000Bits), -10_000.0)
        XCTAssertEqual(Float16Codec.decode(Float16Codec.neg30000Bits), -30_000.0)
        XCTAssertEqual(Float16Codec.decode(Float16Codec.encode(0.5)), 0.5, accuracy: 1e-4)
        XCTAssertEqual(Float16Codec.decode(Float16Codec.encode(-3.25)), -3.25, accuracy: 1e-3)
    }

    func testMPSGraphVersionComparison() {
        XCTAssertTrue(ANEEnvironment.isVersion("7.0.80", lessThanOrEqualTo: "7.0.80"))
        XCTAssertTrue(ANEEnvironment.isVersion("7.0.80", lessThanOrEqualTo: "7.1.0"))
        XCTAssertTrue(ANEEnvironment.isVersion("7.0", lessThanOrEqualTo: "7.0.0"))
        XCTAssertFalse(ANEEnvironment.isVersion("7.2.0", lessThanOrEqualTo: "7.1.9"))
        XCTAssertFalse(ANEEnvironment.isVersion("8.0", lessThanOrEqualTo: "7.99.99"))
    }

    // MARK: - MmapMatrix Tests

    func testParseNumPyHeaderV1AndV2AndV3() throws {
        let dict = "{'descr': '<f2', 'fortran_order': False, 'shape': (248320, 1024), }"
        for major: UInt8 in [1, 2, 3] {
            let headerData = makeNumPyHeaderBytes(major: major, minor: 0, dict: dict)
            let parsed = try MmapMatrix.parseNumPyHeader(headerData)
            XCTAssertEqual(parsed.majorVersion, major)
            XCTAssertEqual(parsed.descr, "<f2")
            XCTAssertFalse(parsed.fortranOrder)
            XCTAssertEqual(parsed.shape, [248_320, 1024])
            XCTAssertEqual(parsed.dataOffset, headerData.count)
            XCTAssertEqual(parsed.dataOffset % 16, 0)
        }
    }

    func testParseNumPyHeaderRejectsMalformedInputs() {
        XCTAssertThrowsError(try MmapMatrix.parseNumPyHeader(Data([1, 2, 3])))
        XCTAssertThrowsError(try MmapMatrix.parseNumPyHeader(Data("NOTNUMPY__123456".utf8)))

        let badVersion = makeNumPyHeaderBytes(
            major: 9,
            dict: "{'descr': '<f2', 'fortran_order': False, 'shape': (2, 2), }"
        )
        XCTAssertThrowsError(try MmapMatrix.parseNumPyHeader(badVersion))

        var truncated = makeNumPyHeaderBytes(
            major: 1,
            dict: "{'descr': '<f2', 'fortran_order': False, 'shape': (2, 2), }"
        )
        truncated = truncated.prefix(15)
        XCTAssertThrowsError(try MmapMatrix.parseNumPyHeader(truncated))
    }

    func testMmapMatrixRawFloat16AndExplicitClose() throws {
        let rows = 3
        let cols = 4
        var values: [UInt16] = []
        for i in 0..<(rows * cols) {
            values.append(Float16Codec.encode(Float(i) * 0.5))
        }
        let rawData = values.withUnsafeBufferPointer { Data(buffer: $0) }
        let url = try makeTempFile(name: "embed.f16", data: rawData)
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }

        let matrix = try MmapMatrix.openRawFloat16(at: url, columns: cols, expectedRows: rows)
        XCTAssertTrue(matrix.isOpen)
        XCTAssertEqual(matrix.rowCount, rows)
        XCTAssertEqual(matrix.columnCount, cols)

        let row1 = try matrix.copyRowUInt16(index: 1)
        XCTAssertEqual(row1.map(Float16Codec.decode), [2.0, 2.5, 3.0, 3.5])
        XCTAssertThrowsError(try matrix.copyRowUInt16(index: -1))
        XCTAssertThrowsError(try matrix.copyRowUInt16(index: 3))

        let gathered = try matrix.copyRowsUInt16(indices: [2, 0])
        XCTAssertEqual(gathered.count, 8)
        XCTAssertEqual(Float16Codec.decode(gathered[0]), 4.0)
        XCTAssertEqual(Float16Codec.decode(gathered[4]), 0.0)

        matrix.close()
        XCTAssertFalse(matrix.isOpen)
        XCTAssertThrowsError(try matrix.copyRowUInt16(index: 0))
        // Safe to call close() multiple times.
        matrix.close()
    }

    func testMmapMatrixNumPyFloat16OpenAndRejectsWrongDtypeOrFortran() throws {
        var data = makeNumPyHeaderBytes(
            major: 1,
            dict: "{'descr': '<f2', 'fortran_order': False, 'shape': (2, 3), }"
        )
        let values: [UInt16] = [1, 2, 3, 4, 5, 6].map { Float16Codec.encode(Float($0)) }
        data.append(values.withUnsafeBufferPointer { Data(buffer: $0) })

        let goodURL = try makeTempFile(name: "embed.npy", data: data)
        defer { try? FileManager.default.removeItem(at: goodURL.deletingLastPathComponent()) }
        let matrix = try MmapMatrix.openNumPyFloat16(at: goodURL, expectedColumns: 3, expectedRows: 2)
        XCTAssertEqual(try matrix.copyRowUInt16(index: 1).map(Float16Codec.decode), [4.0, 5.0, 6.0])
        matrix.close()

        var wrongDtype = makeNumPyHeaderBytes(
            major: 1,
            dict: "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }"
        )
        wrongDtype.append(Data(repeating: 0, count: 24))
        let wrongURL = try makeTempFile(name: "wrong.npy", data: wrongDtype)
        defer { try? FileManager.default.removeItem(at: wrongURL.deletingLastPathComponent()) }
        XCTAssertThrowsError(try MmapMatrix.openNumPyFloat16(at: wrongURL))

        var fortran = makeNumPyHeaderBytes(
            major: 2,
            dict: "{'descr': '<f2', 'fortran_order': True, 'shape': (2, 3), }"
        )
        fortran.append(Data(repeating: 0, count: 12))
        let fortranURL = try makeTempFile(name: "fortran.npy", data: fortran)
        defer { try? FileManager.default.removeItem(at: fortranURL.deletingLastPathComponent()) }
        XCTAssertThrowsError(try MmapMatrix.openNumPyFloat16(at: fortranURL))

        var truncated = makeNumPyHeaderBytes(
            major: 1,
            dict: "{'descr': '<f2', 'fortran_order': False, 'shape': (2, 3), }"
        )
        truncated.append(Data(repeating: 0, count: 4))
        let shortURL = try makeTempFile(name: "short.npy", data: truncated)
        defer { try? FileManager.default.removeItem(at: shortURL.deletingLastPathComponent()) }
        XCTAssertThrowsError(try MmapMatrix.openNumPyFloat16(at: shortURL))
    }

    // MARK: - QwenASREngine Pure Logic Tests

    func testASRRoPETablesPositionZeroAndHalfSplit() {
        let (cosBits, sinBits) = QwenASREngine.buildRoPETables(start: 0, count: 4)
        XCTAssertEqual(cosBits.count, 4 * QwenASREngine.headDim)
        XCTAssertEqual(sinBits.count, 4 * QwenASREngine.headDim)

        // Position 0: cos = 1, sin = 0 across all dims.
        for j in 0..<QwenASREngine.headDim {
            XCTAssertEqual(cosBits[j], Float16Codec.oneBits)
            XCTAssertEqual(sinBits[j], Float16Codec.zeroBits)
        }
        // Position 1: non-interleaved half-split cos[1, j] == cos[1, j + 64].
        let row1 = QwenASREngine.headDim
        for j in 0..<(QwenASREngine.headDim / 2) {
            XCTAssertEqual(cosBits[row1 + j], cosBits[row1 + j + 64])
            XCTAssertEqual(sinBits[row1 + j], sinBits[row1 + j + 64])
        }
        // Angle at j=0, pos=1 is 1.0 radian.
        XCTAssertEqual(Float16Codec.decode(cosBits[row1]), Float(cos(1.0)), accuracy: 2e-3)
        XCTAssertEqual(Float16Codec.decode(sinBits[row1]), Float(sin(1.0)), accuracy: 2e-3)
    }

    func testASRCausalMaskLayout() {
        let cap = 8
        let block = 4
        let start = 3
        let cols = cap + block
        let mask = QwenASREngine.buildCausalMask(start: start, blockSize: block, capacity: cap)
        XCTAssertEqual(mask.count, block * cols)

        for t in 0..<block {
            for c in 0..<cap {
                XCTAssertEqual(mask[t * cols + c], c < start ? 0 : QwenASREngine.negMaskBits)
            }
            for i in 0..<block {
                XCTAssertEqual(mask[t * cols + cap + i], i <= t ? 0 : QwenASREngine.negMaskBits)
            }
        }
    }

    func testASRPromptPartsAndLanguageParsing() {
        let (head, tail) = QwenASREngine.buildPromptParts(contextTokens: [42, 43], forcedLanguageTokens: [11528, 8453, 151704])
        XCTAssertEqual(head, [151644, 8948, 198, 42, 43, 151645, 198, 151644, 872, 198, 151669])
        XCTAssertEqual(tail, [151670, 151645, 198, 151644, 77091, 198, 11528, 8453, 151704])

        let split = QwenASREngine.splitAutoLanguageTokens([11528, 8453, 151704, 100, 101])
        XCTAssertEqual(split.languageTokens, [11528, 8453])
        XCTAssertEqual(split.transcriptTokens, [100, 101])

        let parsedZH = QwenASREngine.parseLanguageAndTranscript(decodedText: "language Chinese<asr_text>你好世界")
        XCTAssertEqual(parsedZH.language, "Chinese")
        XCTAssertEqual(parsedZH.transcript, "你好世界")

        let parsedNone = QwenASREngine.parseLanguageAndTranscript(decodedText: "language None<asr_text>")
        XCTAssertEqual(parsedNone.language, "")
        XCTAssertEqual(parsedNone.transcript, "")

        let parsedForced = QwenASREngine.parseLanguageAndTranscript(decodedText: "Hello there", forcedLanguage: "English")
        XCTAssertEqual(parsedForced.language, "English")
        XCTAssertEqual(parsedForced.transcript, "Hello there")
    }

    func testASRTokenBudgetPrefixReuseAndHotwords() {
        XCTAssertEqual(QwenASREngine.tokenBudget(maxTokens: 512, audioSeconds: 2.0, promptLength: 100), 44)
        XCTAssertEqual(QwenASREngine.tokenBudget(maxTokens: 512, audioSeconds: 40.0, promptLength: 420), 28)

        let rowW = 4
        let prev: [UInt16] = [1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3]
        let currMatch: [UInt16] = [1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3]
        // Caps at currentRows - 1 so at least 1 row runs.
        XCTAssertEqual(QwenASREngine.prefixReuseStart(previous: prev, previousRows: 3, current: currMatch, currentRows: 3, rowWidth: rowW), 2)

        let currDiff: [UInt16] = [1, 1, 1, 1,  9, 2, 2, 2,  3, 3, 3, 3]
        XCTAssertEqual(QwenASREngine.prefixReuseStart(previous: prev, previousRows: 3, current: currDiff, currentRows: 3, rowWidth: rowW), 1)
        XCTAssertEqual(QwenASREngine.prefixReuseStart(previous: [], previousRows: 0, current: currDiff, currentRows: 3, rowWidth: rowW), 0)

        XCTAssertEqual(QwenASREngine.formatHotwordContext(["  CoreAI ", "", "Qwen3-ASR"]), "CoreAI, Qwen3-ASR")
    }

    func testASRTopKAlternatives() {
        let confident = QwenASREngine.topKFromShards(
            shards: [[0.0, 10.0, 0.0], [0.0, 0.0, 0.0]],
            shardSize: 3,
            topK: 3,
            minProb: 0.025,
            confidenceThreshold: 0.9
        )
        XCTAssertEqual(confident.argmaxID, 1)
        XCTAssertGreaterThan(confident.confidence, 0.9)
        XCTAssertTrue(confident.alternatives.isEmpty)

        let uncertain = QwenASREngine.topKFromShards(
            shards: [[2.0, 1.8, -5.0], [1.5, -5.0, -5.0]],
            shardSize: 3,
            topK: 5,
            minProb: 0.025,
            confidenceThreshold: 0.9
        )
        XCTAssertEqual(uncertain.argmaxID, 0)
        XCTAssertLessThan(uncertain.confidence, 0.9)
        XCTAssertEqual(uncertain.alternatives.map(\.tokenID), [0, 1, 3])
    }

    func testASRResultDefaultsAndExplicitTelemetryFields() {
        let defaultResult = ASRTranscriptionResult(
            rawText: "hello",
            detectedLanguage: "English",
            tokenIDs: [10, 11],
            alternatives: [],
            totalMs: 42,
            encoderCacheHits: 1,
            reusedPromptRows: 4,
            decoderCalls: 2
        )
        XCTAssertEqual(defaultResult.rawOutputTokenIDs, [])
        XCTAssertFalse(defaultResult.hadNonFiniteLogits)
        XCTAssertEqual(defaultResult.encoderMs, 0)
        XCTAssertEqual(defaultResult.decoderMs, 0)

        let populated = ASRTranscriptionResult(
            rawText: "你好",
            detectedLanguage: "Chinese",
            tokenIDs: [200],
            fullTokenIDs: [11528, 151704, 200],
            alternatives: [],
            encoderMs: 120,
            totalMs: 310,
            encoderCacheHits: 0,
            reusedPromptRows: 0,
            decoderCalls: 3,
            rawOutputTokenIDs: [11528, 151704, 200],
            hadNonFiniteLogits: true,
            decoderMs: 185
        )
        XCTAssertEqual(populated.rawOutputTokenIDs, [11528, 151704, 200])
        XCTAssertTrue(populated.hadNonFiniteLogits)
        XCTAssertEqual(populated.encoderMs, 120)
        XCTAssertEqual(populated.decoderMs, 185)
    }

    func testASRInspectShardsGuardsNaNAndInf() {
        let mixed = QwenASREngine.inspectShards(
            shards: [[.nan, .infinity, 1.5, -.infinity], [2.5, .nan, -1.0, 2.0]],
            shardSize: 4,
            computeTopK: true,
            topK: 3,
            minProb: 0.025,
            confidenceThreshold: 0.9
        )
        XCTAssertEqual(mixed.argmaxID, 4)
        XCTAssertTrue(mixed.hadNonFinite)
        XCTAssertEqual(mixed.nonFiniteCount, 4)
        XCTAssertEqual(mixed.minFinite ?? 999, -1.0, accuracy: 1e-5)
        XCTAssertEqual(mixed.maxFinite ?? -999, 2.5, accuracy: 1e-5)
        XCTAssertEqual(mixed.alternatives.map(\.tokenID), [4, 7, 2])

        let argmaxOnly = QwenASREngine.inspectShards(
            shards: [[.nan, 0.2], [1.7, .infinity]],
            shardSize: 2,
            computeTopK: false
        )
        XCTAssertEqual(argmaxOnly.argmaxID, 2)
        XCTAssertTrue(argmaxOnly.hadNonFinite)
        XCTAssertEqual(argmaxOnly.nonFiniteCount, 2)

        let allNaN = QwenASREngine.inspectShards(
            shards: [[.nan, .nan], [.infinity, -.infinity]],
            shardSize: 2,
            computeTopK: true,
            topK: 3
        )
        XCTAssertNil(allNaN.argmaxID)
        XCTAssertTrue(allNaN.hadNonFinite)
        XCTAssertEqual(allNaN.nonFiniteCount, 4)
        XCTAssertNil(allNaN.minFinite)
        XCTAssertNil(allNaN.maxFinite)

        let topKAllNaN = QwenASREngine.topKFromShards(
            shards: [[.nan, .nan], [.nan, .nan]],
            shardSize: 2,
            topK: 2
        )
        XCTAssertEqual(topKAllNaN.argmaxID, QwenASREngine.endoftextID)
        XCTAssertTrue(topKAllNaN.alternatives.isEmpty)
    }

    func testASRPrefixCacheCommitAndClearInvariant() {
        let engine = QwenASREngine()
        XCTAssertEqual(engine.cachedPromptRowCount, 0)
        engine.commitPromptPrefix(embeddings: [UInt16](repeating: 1, count: 16), rows: 4)
        XCTAssertEqual(engine.cachedPromptRowCount, 4)
        engine.clearPromptPrefixCache()
        XCTAssertEqual(engine.cachedPromptRowCount, 0)
    }

    func testTensorSpecLayoutMismatchValidation() {
        let spec = TensorSpec(
            name: "x",
            scalarType: .float16,
            shape: [1, 2048, 1, 64],
            preferredStrides: [131_072, 64, 64, 1],
            minimumByteCount: 262_144,
            hasDynamicShape: false
        )
        XCTAssertNil(
            spec.layoutMismatchDescription(
                context: "chunk1: input 'x'",
                scalarType: .float16,
                shape: [1, 2048, 1, 64],
                strides: [131_072, 64, 64, 1]
            )
        )
        let strideErr = spec.layoutMismatchDescription(
            context: "chunk1: input 'x'",
            scalarType: .float16,
            shape: [1, 2048, 1, 64],
            strides: [163_840, 80, 80, 1]
        )
        XCTAssertNotNil(strideErr)
        XCTAssertTrue(strideErr?.contains("[131072, 64, 64, 1]") ?? false)
        XCTAssertTrue(strideErr?.contains("[163840, 80, 80, 1]") ?? false)

        let scalarErr = spec.layoutMismatchDescription(
            context: "chunk1: input 'x'",
            scalarType: .float32,
            shape: [1, 2048, 1, 64],
            strides: [131_072, 64, 64, 1]
        )
        XCTAssertNotNil(scalarErr)

        let shapeErr = spec.layoutMismatchDescription(
            context: "chunk1: input 'x'",
            scalarType: .float16,
            shape: [1, 1024, 1, 64],
            strides: [131_072, 64, 64, 1]
        )
        XCTAssertNotNil(shapeErr)

        let dynamicSpec = TensorSpec(
            name: "dyn",
            scalarType: .float16,
            shape: [1, 64],
            preferredStrides: [80, 1],
            minimumByteCount: 160,
            hasDynamicShape: true
        )
        XCTAssertNotNil(
            dynamicSpec.layoutMismatchDescription(
                context: "fn: input 'dyn'",
                scalarType: .float16,
                shape: [1, 32],
                strides: [64, 1]
            )
        )
        XCTAssertNil(
            dynamicSpec.layoutMismatchDescription(
                context: "fn: input 'dyn'",
                scalarType: .float16,
                shape: [1, 32],
                strides: [80, 1]
            )
        )
    }

    // MARK: - QwenTidyEngine Pure Logic Tests

    func testTidyTreeControlTensorsLinearChainAndPadding() {
        // Chain of 3 tokens (0 -> 1 -> 2) inside T = 8, committing 2 rows.
        let nodes = [
            QwenTidyEngine.TreeNode(token: 10, parent: -1),
            QwenTidyEngine.TreeNode(token: 20, parent: 0),
            QwenTidyEngine.TreeNode(token: 30, parent: 1)
        ]
        let T = 8
        let histCols = T + 3
        let one = Float16Codec.oneBits
        let ctrl = QwenTidyEngine.TreeControlTensors.build(nodes: nodes, width: T, commit: 2)

        XCTAssertEqual(ctrl.depths, [0, 1, 2])
        // Row 2 has ancestors 0, 1, 2.
        XCTAssertEqual(ctrl.anc[2 * T + 0], one)
        XCTAssertEqual(ctrl.anc[2 * T + 1], one)
        XCTAssertEqual(ctrl.anc[2 * T + 2], one)
        XCTAssertEqual(ctrl.anc[0 * T + 1], 0)
        // Padding row 7 is its own root.
        XCTAssertEqual(ctrl.anc[7 * T + 7], one)
        XCTAssertEqual(ctrl.anc[7 * T + 0], 0)

        // For node 0 (depth 0, parent -1): k=1 -> col 2, k=2 -> col 1, k=3 -> col 0.
        XCTAssertEqual(ctrl.tsel[0 * T * histCols + 0 * histCols + 2], one)
        XCTAssertEqual(ctrl.tsel[1 * T * histCols + 0 * histCols + 1], one)
        XCTAssertEqual(ctrl.tsel[2 * T * histCols + 0 * histCols + 0], one)
        // For node 2 (depth 2, parent 1): k=1 -> row 1 (col 3+1=4), k=2 -> row 0 (col 3+0=3), k=3 -> history col 2.
        XCTAssertEqual(ctrl.tsel[0 * T * histCols + 2 * histCols + 4], one)
        XCTAssertEqual(ctrl.tsel[1 * T * histCols + 2 * histCols + 3], one)
        XCTAssertEqual(ctrl.tsel[2 * T * histCols + 2 * histCols + 2], one)

        XCTAssertEqual(ctrl.cmask, [one, one, 0, 0, 0, 0, 0, 0])
        XCTAssertEqual(ctrl.clast, [0, one, 0, 0, 0, 0, 0, 0])
    }

    func testTidyPrefillControlsRoPEAndMask() {
        let (valid, selOut) = QwenTidyEngine.buildPrefillControls(n: 5, width: 64)
        XCTAssertEqual(valid.prefix(5), [UInt16](repeating: Float16Codec.oneBits, count: 5)[...])
        XCTAssertEqual(valid[5], 0)
        let cols = 67
        XCTAssertEqual(selOut[0 * cols + 5], Float16Codec.oneBits)
        XCTAssertEqual(selOut[1 * cols + 6], Float16Codec.oneBits)
        XCTAssertEqual(selOut[2 * cols + 7], Float16Codec.oneBits)

        let (cosBits, sinBits) = QwenTidyEngine.buildRoPETables(positions: [0, 2])
        XCTAssertEqual(cosBits.count, 2 * 64)
        for j in 0..<64 {
            XCTAssertEqual(cosBits[j], Float16Codec.oneBits)
            XCTAssertEqual(sinBits[j], Float16Codec.zeroBits)
        }
        for j in 0..<32 {
            XCTAssertEqual(cosBits[64 + j], cosBits[64 + j + 32])
            XCTAssertEqual(sinBits[64 + j], sinBits[64 + j + 32])
        }

        let mask = QwenTidyEngine.buildMask(position: 3, capacity: 8)
        XCTAssertEqual(mask, [0, 0, 0, QwenTidyEngine.negMaskBits, QwenTidyEngine.negMaskBits, QwenTidyEngine.negMaskBits, QwenTidyEngine.negMaskBits, QwenTidyEngine.negMaskBits])
    }

    func testTidyDraftCandidatesAndFastArgmax() {
        // Prefers latest 3->2->1 match in rawIds over out.dropLast().
        let raw = [1, 2, 3, 4, 5, 2, 3, 9, 10, 11]
        XCTAssertEqual(QwenTidyEngine.buildDraftCandidates(out: [2, 3], rawIds: raw, maxDraft: 3), [9, 10, 11])

        // Falls back to out.dropLast() when rawIds has no match.
        XCTAssertEqual(QwenTidyEngine.buildDraftCandidates(out: [40, 41, 42, 40, 41], rawIds: [1, 2, 3], maxDraft: 2), [42, 40])
        XCTAssertEqual(QwenTidyEngine.buildDraftCandidates(out: [10], rawIds: [10, 20], maxDraft: 0), [])

        let pm: [Float] = [1.0, 9.5, 2.0, 4.0]
        let logits: [Float] = [0, 5, 0, 1, 9.5, 3, 0, 0, 0, 0, 0, 0]
        // Part 1 owns indices 3..<6; max is index 4 (value 9.5).
        XCTAssertEqual(QwenTidyEngine.fastArgmaxFromPartMax(pmRow: pm, logitsRow: logits, partWidth: 3), 4)

        // NaN in pm[0] must not poison argmax into always choosing part 0.
        let nanPM: [Float] = [.nan, 2.0, .infinity, 4.0]
        let nanLogits: [Float] = [9, 9, 9, 0, 2.0, 0, .nan, .nan, .nan, 1.0, .nan, 4.0]
        XCTAssertEqual(try? QwenTidyEngine.checkedFastArgmaxFromPartMax(pmRow: nanPM, logitsRow: nanLogits, partWidth: 3), 11)

        // All non-finite partition maxima or winning-partition logits must throw.
        XCTAssertThrowsError(try QwenTidyEngine.checkedFastArgmaxFromPartMax(pmRow: [.nan, .infinity], logitsRow: [1, 2, 3, 4], partWidth: 2))
        XCTAssertThrowsError(try QwenTidyEngine.checkedFastArgmaxFromPartMax(pmRow: [1.0, 5.0], logitsRow: [1, 2, .nan, .infinity], partWidth: 2))
        XCTAssertEqual(QwenTidyEngine.fastArgmaxFromPartMax(pmRow: [.nan, .nan], logitsRow: [.nan, .nan], partWidth: 1), QwenTidyEngine.eosTokenID)
    }

    func testTidyPrefixSeamAndCacheInvalidation() {
        XCTAssertTrue(QwenTidyEngine.prefixSeamMatches(promptIDs: [1, 2, 3, 4], headIDs: [1, 2]))
        XCTAssertFalse(QwenTidyEngine.prefixSeamMatches(promptIDs: [1, 9, 3, 4], headIDs: [1, 2]))
        XCTAssertFalse(QwenTidyEngine.prefixSeamMatches(promptIDs: [1, 2], headIDs: []))
        XCTAssertFalse(QwenTidyEngine.prefixSeamMatches(promptIDs: [1], headIDs: [1, 2]))

        let engine = QwenTidyEngine()
        XCTAssertFalse(engine.hasCachedPrefix)
        engine.seedPrefixCacheForTesting(presetID: "default", headIDs: [1, 2, 3])
        XCTAssertTrue(engine.hasCachedPrefix)
        engine.invalidatePrefixCacheAndReset()
        XCTAssertFalse(engine.hasCachedPrefix)
    }

    func testTidyRunawayRepeatAndCleanOutputLine() {
        XCTAssertFalse(QwenTidyEngine.hasRunawayRepeat([1, 2, 1, 2, 3]))
        XCTAssertFalse(QwenTidyEngine.hasRunawayRepeat([5, 5, 5, 5, 5, 5, 5])) // 7x < 8
        XCTAssertTrue(QwenTidyEngine.hasRunawayRepeat([5, 5, 5, 5, 5, 5, 5, 5])) // 8x single token
        XCTAssertTrue(QwenTidyEngine.hasRunawayRepeat([10, 11, 10, 11, 10, 11, 10, 11])) // 4x bigram
        XCTAssertFalse(QwenTidyEngine.hasRunawayRepeat([10, 11, 10, 11, 10, 11])) // 3x bigram allowed
        let longPhrase = Array(100..<120) // 20 tokens
        XCTAssertTrue(QwenTidyEngine.hasRunawayRepeat(longPhrase + longPhrase + longPhrase)) // 3x long phrase

        XCTAssertEqual(QwenTidyEngine.cleanOutputLine("  Hello world.\nSpoken: extra"), "Hello world.")
        XCTAssertEqual(QwenTidyEngine.cleanOutputLine("你好！\r\n忽略"), "你好！")
    }

    // MARK: - MemoryMonitor Sanity Test

    func testMemoryMonitorReturnsNonNegativeValues() {
        XCTAssertGreaterThanOrEqual(MemoryMonitor.availableMemoryMB(), 0)
        if let footprint = MemoryMonitor.physFootprintMB() {
            XCTAssertGreaterThanOrEqual(footprint, 0)
        }
        XCTAssertGreaterThanOrEqual(MemoryMonitor.availableDiskBytes(), 0)
    }
}
