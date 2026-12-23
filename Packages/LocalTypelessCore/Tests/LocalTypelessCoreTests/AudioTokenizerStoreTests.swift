import Foundation
import XCTest
@testable import LocalTypelessEngine

final class AudioTokenizerStoreTests: XCTestCase {
    // MARK: - GPT2ByteAlphabet

    func testGPT2ByteAlphabetBijectivityAll256Bytes() {
        XCTAssertEqual(GPT2ByteAlphabet.byteToScalar.count, 256)
        XCTAssertEqual(GPT2ByteAlphabet.unicodeToByte.count, 256)

        let allBytes = (0...255).map { UInt8($0) }
        let encoded = GPT2ByteAlphabet.encode(allBytes)
        XCTAssertEqual(encoded.unicodeScalars.count, 256)

        let decoded = GPT2ByteAlphabet.decode(encoded)
        XCTAssertEqual(decoded, allBytes)

        // Spot-check identity printable ranges and shifted whitespace/control bytes.
        XCTAssertEqual(GPT2ByteAlphabet.byteToScalar[33], UnicodeScalar(33))   // '!'
        XCTAssertEqual(GPT2ByteAlphabet.byteToScalar[126], UnicodeScalar(126)) // '~'
        XCTAssertEqual(GPT2ByteAlphabet.byteToScalar[161], UnicodeScalar(161)) // '¡'
        XCTAssertEqual(GPT2ByteAlphabet.byteToScalar[172], UnicodeScalar(172)) // '¬'
        XCTAssertEqual(GPT2ByteAlphabet.byteToScalar[174], UnicodeScalar(174)) // '®'
        XCTAssertEqual(GPT2ByteAlphabet.byteToScalar[255], UnicodeScalar(255)) // 'ÿ'
        XCTAssertEqual(GPT2ByteAlphabet.byteToScalar[0], UnicodeScalar(256))   // U+0100
        XCTAssertEqual(GPT2ByteAlphabet.byteToScalar[32], UnicodeScalar(288))  // ' ' -> Ġ (U+0120)
        XCTAssertEqual(GPT2ByteAlphabet.byteToScalar[173], UnicodeScalar(323)) // U+0143
    }

    // MARK: - QwenBPETokenizer

    private func makeSyntheticTokenizer(useAdditionalMerge: Bool = true) -> QwenBPETokenizer {
        // Base 256 byte vocab covers every UTF-8 byte losslessly.
        var vocab: [String: Int] = [:]
        for b in 0..<256 {
            vocab[GPT2ByteAlphabet.byteToString[b]] = b
        }
        var nextID = 256
        func addVocab(_ raw: String) {
            let key = GPT2ByteAlphabet.encode(raw)
            if vocab[key] == nil {
                vocab[key] = nextID
                nextID += 1
            }
        }

        addVocab("he")
        addVocab("hel")
        addVocab("hell")
        addVocab("hello")
        addVocab("你好")

        var merges: [(String, String)] = []
        if useAdditionalMerge {
            merges.append((GPT2ByteAlphabet.encode("h"), GPT2ByteAlphabet.encode("e")))
            merges.append((GPT2ByteAlphabet.encode("he"), GPT2ByteAlphabet.encode("l")))
            merges.append((GPT2ByteAlphabet.encode("hel"), GPT2ByteAlphabet.encode("l")))
            merges.append((GPT2ByteAlphabet.encode("hell"), GPT2ByteAlphabet.encode("o")))
            let zhBytes = Array("你好".utf8)
            let p1 = GPT2ByteAlphabet.encode(Array(zhBytes[0..<3]))
            let p2 = GPT2ByteAlphabet.encode(Array(zhBytes[3..<6]))
            merges.append((p1, p2))
        }

        let specials: [String: Int] = [
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "<|endoftext|>": 151643
        ]
        let added: [String: Int] = [
            "<asr_text>": 151704
        ]
        return QwenBPETokenizer(vocab: vocab, merges: merges, specialTokens: specials, addedTokens: added)
    }

    func testTokenizerRoundTripMultilingualEmojiAndSpecials() {
        let tok = makeSyntheticTokenizer()
        let samples = [
            "hello world!",
            "你好，世界！",
            "hello 你好 123 🎉🚀",
            "line1\n  line2\t?!...",
            "cafe\u{0301} na\u{00EF}ve"
        ]
        for text in samples {
            let ids = tok.encode(text)
            XCTAssertFalse(ids.isEmpty)
            XCTAssertEqual(tok.decode(ids), text.precomposedStringWithCanonicalMapping)
        }

        // Inline special + added tokens must match before BPE splitting.
        let withSpecials = "<|im_start|>hello<asr_text>你好<|im_end|>"
        let ids = tok.encode(withSpecials)
        XCTAssertEqual(ids.first, 151644)
        XCTAssertTrue(ids.contains(151704))
        XCTAssertEqual(ids.last, 151645)
        XCTAssertEqual(tok.decode(ids, skipSpecialTokens: true), "hello<asr_text>你好")
        XCTAssertEqual(tok.decode(ids, skipSpecialTokens: false), withSpecials)

        // Single-token raw byte streaming must reconstruct multi-byte UTF-8 safely.
        let emoji = "🎉"
        let emojiIDs = tok.encode(emoji)
        var raw = Data()
        for id in emojiIDs {
            raw.append(tok.decodeSingleToken(id))
        }
        XCTAssertEqual(String(data: raw, encoding: .utf8), emoji)
    }

    func testTokenizerLoadsStringAndArrayMergeFormatsFromJSON() throws {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var vocab: [String: Int] = [:]
        for b in 0..<256 {
            vocab[GPT2ByteAlphabet.byteToString[b]] = b
        }
        vocab["hi"] = 256

        let stringFormat: [String: Any] = [
            "model": [
                "vocab": vocab,
                "merges": ["h i"]
            ],
            "added_tokens": [
                ["id": 151645, "content": "<|im_end|>", "special": true]
            ]
        ]
        let arrayFormat: [String: Any] = [
            "model": [
                "vocab": vocab,
                "merges": [["h", "i"]]
            ],
            "added_tokens": [
                ["id": 151645, "content": "<|im_end|>", "special": true]
            ]
        ]

        let strURL = tempDir.appendingPathComponent("tok_str.json")
        let arrURL = tempDir.appendingPathComponent("tok_arr.json")
        try JSONSerialization.data(withJSONObject: stringFormat).write(to: strURL)
        try JSONSerialization.data(withJSONObject: arrayFormat).write(to: arrURL)

        let tokStr = try QwenBPETokenizer(tokenizerJSONURL: strURL)
        let tokArr = try QwenBPETokenizer(tokenizerJSONURL: arrURL)

        XCTAssertEqual(tokStr.encode("hi<|im_end|>"), [256, 151645])
        XCTAssertEqual(tokArr.encode("hi<|im_end|>"), [256, 151645])
        XCTAssertEqual(tokStr.decode([256, 151645]), "hi")
        XCTAssertEqual(tokArr.decode([256, 151645]), "hi")
    }

    func testTokenizerLoadsVocabAndMergesTXT() throws {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var vocab: [String: Int] = [:]
        for b in 0..<256 {
            vocab[GPT2ByteAlphabet.byteToString[b]] = b
        }
        vocab["ok"] = 256

        let mergesTXT = "#version: 0.2\no k\n"
        let config: [String: Any] = [
            "added_tokens_decoder": [
                "151644": ["content": "<|im_start|>", "special": true],
                "151704": ["content": "<asr_text>", "special": false]
            ]
        ]

        try JSONSerialization.data(withJSONObject: vocab).write(to: tempDir.appendingPathComponent("vocab.json"))
        try Data(mergesTXT.utf8).write(to: tempDir.appendingPathComponent("merges.txt"))
        try JSONSerialization.data(withJSONObject: config).write(to: tempDir.appendingPathComponent("tokenizer_config.json"))

        let tok = try QwenBPETokenizer(modelDirectory: tempDir)
        XCTAssertEqual(tok.encode("<|im_start|>ok<asr_text>"), [151644, 256, 151704])
        XCTAssertEqual(tok.decode([151644, 256, 151704], skipSpecialTokens: true), "ok<asr_text>")
    }

    // MARK: - MelSpectrogram & Silence

    func testValidEncoderTokenCountEdgeCases() {
        XCTAssertEqual(MelSpectrogram.validEncoderTokenCount(forFrameCount: -5), 0)
        XCTAssertEqual(MelSpectrogram.validEncoderTokenCount(forFrameCount: 0), 0)
        XCTAssertEqual(MelSpectrogram.validEncoderTokenCount(forFrameCount: 1), 1)
        XCTAssertEqual(MelSpectrogram.validEncoderTokenCount(forFrameCount: 8), 1)
        XCTAssertEqual(MelSpectrogram.validEncoderTokenCount(forFrameCount: 9), 2)
        XCTAssertEqual(MelSpectrogram.validEncoderTokenCount(forFrameCount: 99), 13)
        XCTAssertEqual(MelSpectrogram.validEncoderTokenCount(forFrameCount: 100), 13)
        XCTAssertEqual(MelSpectrogram.validEncoderTokenCount(forFrameCount: 101), 14)
        XCTAssertEqual(MelSpectrogram.validEncoderTokenCount(forFrameCount: 800), 104)
        XCTAssertEqual(MelSpectrogram.validEncoderTokenCount(forFrameCount: 900), 117)
    }

    func testMelSpectrogramShapesFiniteValuesAndWindowing() {
        let extractor = MelSpectrogram()

        // 2.5 seconds sine wave at 440 Hz -> 250 frames.
        let count = 40_000
        var sine = [Float](repeating: 0, count: count)
        for i in 0..<count {
            sine[i] = 0.25 * sinf(2.0 * Float.pi * 440.0 * Float(i) / 16_000.0)
        }

        let (mel, validFrames) = extractor.compute(samples: sine, maxFrames: 800)
        XCTAssertEqual(validFrames, 250)
        XCTAssertEqual(mel.count, 128 * 800)
        XCTAssertTrue(mel.allSatisfy(\.isFinite))
        // Normalized Whisper log-mel values stay bounded around [-1.0, 2.0] and padded tail is 0.
        XCTAssertEqual(mel[0 * 800 + 250], 0.0)

        let f16 = MelSpectrogram.samplesToFloat16(Array(mel.prefix(64)))
        XCTAssertEqual(f16.count, 64)

        // 10 seconds -> 1000 frames -> 2 windows (800 + 200).
        let tenSeconds = [Float](repeating: 0.05, count: 160_000)
        let windows = extractor.computeWindowed(samples: tenSeconds, windowFrames: 800)
        XCTAssertEqual(windows.count, 2)
        XCTAssertEqual(windows[0].validFrames, 800)
        XCTAssertEqual(windows[0].validTokens, 104)
        XCTAssertEqual(windows[0].mel.count, 128 * 800)
        XCTAssertEqual(windows[1].validFrames, 200)
        XCTAssertEqual(windows[1].validTokens, 26)
        XCTAssertEqual(windows[1].mel.count, 128 * 800)
    }

    func testAudioSilenceDetection() {
        XCTAssertTrue(AudioCaptureService.isSilent([]))
        XCTAssertTrue(AudioCaptureService.isSilent([Float](repeating: 0.0, count: 1600)))
        XCTAssertTrue(AudioCaptureService.isSilent([Float](repeating: 0.002, count: 1600), threshold: 0.008))
        XCTAssertFalse(AudioCaptureService.isSilent([Float](repeating: 0.05, count: 1600), threshold: 0.008))

        // Quiet speech burst (0.2s @ 0.005) buffered by long silence must NOT be dropped.
        var paddedSpeech = [Float](repeating: 0.0, count: 32_000) // 2.0s total
        for i in 12_800..<16_000 { // 0.2s burst in the middle
            paddedSpeech[i] = 0.005
        }
        let metrics = AudioCaptureService.computeMetrics(paddedSpeech, sampleRate: 16_000)
        XCTAssertEqual(metrics.peak, 0.005, accuracy: 1e-6)
        XCTAssertLessThan(metrics.rms, 0.002) // Whole-clip RMS is diluted by silence.
        XCTAssertEqual(metrics.maxWindowRMS, 0.005, accuracy: 1e-5)
        XCTAssertFalse(AudioCaptureService.isSilent(paddedSpeech))

        // Truly quiet noise floor stays silent.
        let noiseFloor = [Float](repeating: 0.0005, count: 16_000)
        XCTAssertTrue(AudioCaptureService.isSilent(noiseFloor))

        // Single non-finite sample does not poison computeMetrics.
        let withNaN: [Float] = [Float.nan, Float.infinity, 0.01, -0.01]
        let nanMetrics = AudioCaptureService.computeMetrics(withNaN, sampleRate: 16_000)
        XCTAssertTrue(nanMetrics.rms.isFinite)
        XCTAssertTrue(nanMetrics.peak.isFinite)
        XCTAssertTrue(nanMetrics.maxWindowRMS.isFinite)
        XCTAssertEqual(nanMetrics.peak, 0.01, accuracy: 1e-6)
    }

    func testAudioMeterLevelDBFSMapping() {
        XCTAssertEqual(AudioCaptureService.meterLevel(rms: 0), 0)
        XCTAssertEqual(AudioCaptureService.meterLevel(rms: 1e-7), 0)
        XCTAssertEqual(AudioCaptureService.meterLevel(rms: .nan), 0)
        XCTAssertEqual(AudioCaptureService.meterLevel(rms: -0.2), 0)

        // -52 dBFS threshold maps to 0; -10 dBFS and louder clamp to 1.
        let neg52 = powf(10.0, -52.0 / 20.0)
        let neg31 = powf(10.0, -31.0 / 20.0)
        let neg10 = powf(10.0, -10.0 / 20.0)
        XCTAssertEqual(AudioCaptureService.meterLevel(rms: neg52), 0.0, accuracy: 1e-3)
        XCTAssertEqual(AudioCaptureService.meterLevel(rms: neg31), 0.5, accuracy: 1e-2)
        XCTAssertEqual(AudioCaptureService.meterLevel(rms: neg10), 1.0, accuracy: 1e-3)
        XCTAssertEqual(AudioCaptureService.meterLevel(rms: 0.9), 1.0)

        // Quiet speech (~0.01 RMS / -40 dBFS) should produce clearly visible meter movement.
        XCTAssertGreaterThan(AudioCaptureService.meterLevel(rms: 0.01), 0.25)
    }

    func testMelSpectrogramSanitizesNonFiniteSamples() {
        let extractor = MelSpectrogram()
        var samples = [Float](repeating: 0.05, count: 16_000)
        samples[100] = .nan
        samples[500] = .infinity
        samples[1200] = -.infinity

        let (mel, validFrames) = extractor.compute(samples: samples, maxFrames: 800)
        XCTAssertEqual(validFrames, 100)
        XCTAssertEqual(mel.count, 128 * 800)
        XCTAssertTrue(mel.allSatisfy(\.isFinite))
    }

    // MARK: - ModelManifest & ModelDownloader

    func testModelManifestTotalsAndMirrorURLs() {
        XCTAssertEqual(ModelManifest.asr.files.count, 31)
        // Total HF repo (2,301,897,729) minus .gitattributes (1,913) and README.md (5,813).
        XCTAssertEqual(ModelManifest.asr.totalBytes, 2_301_890_003)

        XCTAssertEqual(ModelManifest.tidy.files.count, 21)
        // Total HF repo (917,771,791) minus .gitattributes (1,870) and README.md (7,351).
        XCTAssertEqual(ModelManifest.tidy.totalBytes, 917_762_570)

        let weightFile = ModelManifest.asr.files.first { $0.relativePath == "e17m.mlmodelc/weights/weight.bin" }!
        XCTAssertEqual(weightFile.sha256, "05b31950cd63a883b1259555a8c000c768803206438c028d919f61e563699fea")

        let hfURL = ModelManifest.asr.downloadURL(for: weightFile, baseURL: "https://huggingface.co/")
        XCTAssertEqual(
            hfURL?.absoluteString,
            "https://huggingface.co/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE/resolve/main/e17m.mlmodelc/weights/weight.bin"
        )

        let mirrorURL = ModelManifest.tidy.downloadURL(
            for: ModelFileSpec(relativePath: "tokenizer.json", expectedBytes: 12_807_196),
            baseURL: "https://hf-mirror.com///"
        )
        XCTAssertEqual(
            mirrorURL?.absoluteString,
            "https://hf-mirror.com/luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE/resolve/main/tokenizer.json"
        )
    }

    func testStreamingSHA256AndModelDownloaderStorage() throws {
        let tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let sampleURL = tempRoot.appendingPathComponent("hello.bin")
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        try Data("hello world".utf8).write(to: sampleURL)
        let digest = try ModelDownloader.streamingSHA256Hex(of: sampleURL)
        XCTAssertEqual(digest, "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9")

        let downloader = ModelDownloader(rootDirectory: tempRoot)
        XCTAssertFalse(downloader.isInstalled(.asr))
        XCTAssertFalse(downloader.isInstalled(.tidy))
        XCTAssertEqual(downloader.installedBytes(.asr), 0)
        XCTAssertEqual(ModelDownloader.recommendedFreeDiskBytes, 15 * 1024 * 1024 * 1024)
    }
}
