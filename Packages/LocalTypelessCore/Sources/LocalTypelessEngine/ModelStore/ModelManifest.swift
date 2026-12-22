import Foundation

/// Logical model bundle managed by `ModelDownloader`.
public enum ModelKind: String, Codable, CaseIterable, Sendable {
    case asr
    case tidy
}

/// Exact specification of a single downloadable artifact inside a Hugging Face model repository.
public struct ModelFileSpec: Codable, Sendable, Equatable {
    public let relativePath: String
    public let expectedBytes: Int64
    public let sha256: String?

    public init(relativePath: String, expectedBytes: Int64, sha256: String? = nil) {
        self.relativePath = relativePath
        self.expectedBytes = expectedBytes
        self.sha256 = sha256
    }
}

/// Exact manifest describing a pre-converted Core AI / Core ML model repository on Hugging Face.
public struct ModelRepoSpec: Codable, Sendable, Equatable {
    public let kind: ModelKind
    public let repoID: String
    public let folderName: String
    public let displayName: String
    public let revision: String
    public let files: [ModelFileSpec]

    public var totalBytes: Int64 {
        files.reduce(0) { $0 + $1.expectedBytes }
    }

    public init(
        kind: ModelKind,
        repoID: String,
        folderName: String,
        displayName: String,
        revision: String = "main",
        files: [ModelFileSpec]
    ) {
        self.kind = kind
        self.repoID = repoID
        self.folderName = folderName
        self.displayName = displayName
        self.revision = revision
        self.files = files
    }

    /// Builds a download URL for `file` against any Hugging Face-compatible mirror (e.g. `https://huggingface.co` or `https://hf-mirror.com`).
    public func downloadURL(for file: ModelFileSpec, baseURL: String = ModelManifest.defaultHuggingFaceBaseURL) -> URL? {
        var trimmed = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        while trimmed.hasSuffix("/") {
            trimmed.removeLast()
        }
        guard !trimmed.isEmpty,
              let root = URL(string: trimmed),
              let scheme = root.scheme?.lowercased(),
              scheme == "https" || scheme == "http",
              root.host != nil else {
            return nil
        }

        var url = root
        for segment in repoID.split(separator: "/") {
            url.appendPathComponent(String(segment))
        }
        url.appendPathComponent("resolve")
        url.appendPathComponent(revision)
        for segment in file.relativePath.split(separator: "/") {
            url.appendPathComponent(String(segment))
        }
        return url
    }
}

/// Static manifests for the two Apache-2.0 pre-converted ANE model repositories.
///
/// Exact byte sizes and SHA-256 digests correspond to:
/// - `luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE` (`68c839bf5f9fe7aed8656461a885e6af492349c2`, skipping `.gitattributes` and `README.md`)
/// - `luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE` (`64f7cf7d5158e9cc07ca954fc492296c1d22a294`, skipping `.gitattributes` and `README.md`)
public enum ModelManifest {
    public static let defaultHuggingFaceBaseURL = "https://huggingface.co"
    public static let mirrorHuggingFaceBaseURL = "https://hf-mirror.com"

    public static let asr = ModelRepoSpec(
        kind: .asr,
        repoID: "luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE",
        folderName: "Qwen3-ASR-1.7B-CoreAI-ANE",
        displayName: "Qwen3-ASR-1.7B (ANE)",
        revision: "main",
        files: [
            ModelFileSpec(relativePath: "LICENSE", expectedBytes: 11_343),
            ModelFileSpec(relativePath: "NOTICE", expectedBytes: 977),
            ModelFileSpec(relativePath: "cai_q4m/build.json", expectedBytes: 156),
            ModelFileSpec(relativePath: "cai_q4m/chunk0.aimodel/main.hash", expectedBytes: 32),
            ModelFileSpec(
                relativePath: "cai_q4m/chunk0.aimodel/main.mlirb",
                expectedBytes: 220_896_332,
                sha256: "3ca3d94f6244b79f6c9daf680eb7206dbf022deeb2d97cee2cff3d15ade38863"
            ),
            ModelFileSpec(relativePath: "cai_q4m/chunk0.aimodel/metadata.json", expectedBytes: 105),
            ModelFileSpec(relativePath: "cai_q4m/chunk1.aimodel/main.hash", expectedBytes: 32),
            ModelFileSpec(
                relativePath: "cai_q4m/chunk1.aimodel/main.mlirb",
                expectedBytes: 220_896_331,
                sha256: "cc7e915df79765dfeff37782e9adbaf657f58448fdc75600628ef82c4f5560a9"
            ),
            ModelFileSpec(relativePath: "cai_q4m/chunk1.aimodel/metadata.json", expectedBytes: 105),
            ModelFileSpec(relativePath: "cai_q4m/chunk2.aimodel/main.hash", expectedBytes: 32),
            ModelFileSpec(
                relativePath: "cai_q4m/chunk2.aimodel/main.mlirb",
                expectedBytes: 220_896_345,
                sha256: "603a3ada4a89998cd27729873bf625aaffee77d5e6bcab568012b079080b71c5"
            ),
            ModelFileSpec(relativePath: "cai_q4m/chunk2.aimodel/metadata.json", expectedBytes: 105),
            ModelFileSpec(relativePath: "cai_q4m/chunk3.aimodel/main.hash", expectedBytes: 32),
            ModelFileSpec(
                relativePath: "cai_q4m/chunk3.aimodel/main.mlirb",
                expectedBytes: 220_896_339,
                sha256: "b890a55fa8971670a3e5eca077be13641ce2e3e57e7aa1a07f80e05341aa020c"
            ),
            ModelFileSpec(relativePath: "cai_q4m/chunk3.aimodel/metadata.json", expectedBytes: 105),
            ModelFileSpec(relativePath: "cai_q4m/head.aimodel/main.hash", expectedBytes: 32),
            ModelFileSpec(
                relativePath: "cai_q4m/head.aimodel/main.mlirb",
                expectedBytes: 156_201_391,
                sha256: "0d6220543a28b43429a2569c194e952766a36de16ab8f32b01f511bbd9c355bd"
            ),
            ModelFileSpec(relativePath: "cai_q4m/head.aimodel/metadata.json", expectedBytes: 105),
            ModelFileSpec(relativePath: "chat_template.json", expectedBytes: 1_161),
            ModelFileSpec(relativePath: "config.json", expectedBytes: 7_188),
            ModelFileSpec(relativePath: "e17m.mlmodelc/analytics/coremldata.bin", expectedBytes: 243),
            ModelFileSpec(relativePath: "e17m.mlmodelc/coremldata.bin", expectedBytes: 389),
            ModelFileSpec(relativePath: "e17m.mlmodelc/metadata.json", expectedBytes: 2_172),
            ModelFileSpec(relativePath: "e17m.mlmodelc/model.mil", expectedBytes: 278_170),
            ModelFileSpec(
                relativePath: "e17m.mlmodelc/weights/weight.bin",
                expectedBytes: 635_009_280,
                sha256: "05b31950cd63a883b1259555a8c000c768803206438c028d919f61e563699fea"
            ),
            ModelFileSpec(
                relativePath: "embed.f16",
                expectedBytes: 622_329_856,
                sha256: "dd3ee448e5ed791fdc97385b2c68a2fc9d7d338ef1d5fa736819d591f32ff8a8"
            ),
            ModelFileSpec(relativePath: "generation_config.json", expectedBytes: 142),
            ModelFileSpec(relativePath: "merges.txt", expectedBytes: 1_671_853),
            ModelFileSpec(relativePath: "preprocessor_config.json", expectedBytes: 330),
            ModelFileSpec(relativePath: "tokenizer_config.json", expectedBytes: 12_487),
            ModelFileSpec(relativePath: "vocab.json", expectedBytes: 2_776_833)
        ]
    )

    public static let tidy = ModelRepoSpec(
        kind: .tidy,
        repoID: "luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE",
        folderName: "Qwen3.5-0.8B-Base-CoreAI-ANE",
        displayName: "Qwen3.5-0.8B Tidy (ANE)",
        revision: "main",
        files: [
            ModelFileSpec(relativePath: "LICENSE", expectedBytes: 11_343),
            ModelFileSpec(relativePath: "NOTICE", expectedBytes: 1_060),
            ModelFileSpec(relativePath: "config.json", expectedBytes: 2_907),
            ModelFileSpec(
                relativePath: "embed_tokens_fp16.npy",
                expectedBytes: 508_559_488,
                sha256: "db4a963917ae2821457647ad1e6545be125fea53a78ac9b9b6fdc0e642118805"
            ),
            ModelFileSpec(relativePath: "lut4_c3p/chunk_L00-07.aimodel/main.hash", expectedBytes: 32),
            ModelFileSpec(
                relativePath: "lut4_c3p/chunk_L00-07.aimodel/main.mlirb",
                expectedBytes: 86_202_247,
                sha256: "09c5f19c83bb845f2b7e5d7e36107ab5a72effa585417f63a89224a373cfe57c"
            ),
            ModelFileSpec(relativePath: "lut4_c3p/chunk_L00-07.aimodel/metadata.json", expectedBytes: 105),
            ModelFileSpec(relativePath: "lut4_c3p/chunk_L08-15.aimodel/main.hash", expectedBytes: 32),
            ModelFileSpec(
                relativePath: "lut4_c3p/chunk_L08-15.aimodel/main.mlirb",
                expectedBytes: 86_202_248,
                sha256: "6cc86ed4e1c79518411726e3464aea400de3a103dc1bdccd17bd228974c6b303"
            ),
            ModelFileSpec(relativePath: "lut4_c3p/chunk_L08-15.aimodel/metadata.json", expectedBytes: 105),
            ModelFileSpec(relativePath: "lut4_c3p/chunk_L16-23.aimodel/main.hash", expectedBytes: 32),
            ModelFileSpec(
                relativePath: "lut4_c3p/chunk_L16-23.aimodel/main.mlirb",
                expectedBytes: 86_202_257,
                sha256: "d81c2e70091b2bb2405a0de3ae1badb0a27c4ba581d6e146e9376ac6208b524a"
            ),
            ModelFileSpec(relativePath: "lut4_c3p/chunk_L16-23.aimodel/metadata.json", expectedBytes: 105),
            ModelFileSpec(relativePath: "lut4_c3p/head.aimodel/main.hash", expectedBytes: 32),
            ModelFileSpec(
                relativePath: "lut4_c3p/head.aimodel/main.mlirb",
                expectedBytes: 127_679_768,
                sha256: "805d566af769d919b72848d965c8e36a134d154a074504ddfb9a8e4f7915df26"
            ),
            ModelFileSpec(relativePath: "lut4_c3p/head.aimodel/metadata.json", expectedBytes: 105),
            ModelFileSpec(relativePath: "lut4_c3p/manifest.json", expectedBytes: 778),
            ModelFileSpec(relativePath: "merges.txt", expectedBytes: 3_353_259),
            ModelFileSpec(
                relativePath: "tokenizer.json",
                expectedBytes: 12_807_196,
                sha256: "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
            ),
            ModelFileSpec(relativePath: "tokenizer_config.json", expectedBytes: 16_712),
            ModelFileSpec(relativePath: "vocab.json", expectedBytes: 6_722_759)
        ]
    )

    public static let all: [ModelRepoSpec] = [asr, tidy]

    public static func spec(for kind: ModelKind) -> ModelRepoSpec {
        switch kind {
        case .asr: return asr
        case .tidy: return tidy
        }
    }
}
