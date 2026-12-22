// SPDX-License-Identifier: Apache-2.0

import Combine
import Foundation
import LocalTypelessIPC

/// Serializes all CoreML / CoreAI / IOSurface model lifecycle and inference calls onto one executor
/// so two threads never run overlapping mutations on shared `IOSurface` buffers.
actor ANEInferenceExecutor {
    private let asrEngine = QwenASREngine()
    private let tidyEngine = QwenTidyEngine()

    var isASRLoaded: Bool { asrEngine.isLoaded }
    var isTidyLoaded: Bool { tidyEngine.isLoaded }

    func loadASR(
        from directory: URL,
        onStatus: (@Sendable (String) -> Void)?
    ) async throws {
        try await asrEngine.load(modelDirectory: directory, onStatus: onStatus)
    }

    func loadTidy(
        from directory: URL,
        onStatus: (@Sendable (String) -> Void)?
    ) async throws {
        try await tidyEngine.load(modelDirectory: directory, onStatus: onStatus)
    }

    func resetASRStreamingCaches() {
        asrEngine.resetStreamingCaches()
    }

    func transcribe(
        samples: [Float],
        language: String,
        hotwords: [String],
        draft: String,
        draftTokenIDs: [Int],
        includeAlternatives: Bool
    ) async throws -> ASRTranscriptionResult {
        try await asrEngine.transcribe(
            samples: samples,
            language: language,
            hotwords: hotwords,
            draft: draft,
            draftTokenIDs: draftTokenIDs,
            includeAlternatives: includeAlternatives
        )
    }

    func tidy(
        rawTranscript: String,
        preset: PromptPreset
    ) async throws -> TidyResult {
        try await tidyEngine.tidy(rawTranscript: rawTranscript, preset: preset)
    }

    func unloadTidy() {
        tidyEngine.unload()
    }

    func unloadAll() {
        tidyEngine.unload()
        asrEngine.unload()
    }
}

/// High-level `@MainActor` orchestration pipeline combining `AudioCaptureService`,
/// `QwenASREngine`, `QwenTidyEngine`, and `ModelDownloader`.
@MainActor
public final class VoicePipeline: ObservableObject {
    // MARK: - Published UI Contract

    @Published public private(set) var phase: DictationPhase = .idle
    @Published public private(set) var isWarm: Bool = false
    @Published public private(set) var isASRLoaded: Bool = false
    @Published public private(set) var isTidyLoaded: Bool = false
    @Published public private(set) var compileStatusMessage: String?
    @Published public private(set) var audioLevel: Float = 0
    @Published public private(set) var rawTranscript: String = ""
    @Published public private(set) var tidiedTranscript: String = ""
    @Published public private(set) var finalText: String = ""
    @Published public private(set) var detectedLanguage: String = ""
    @Published public private(set) var alternatives: [[WordAlternative]] = []
    @Published public private(set) var lastASRMs: Int = 0
    @Published public private(set) var lastTidyMs: Int = 0
    @Published public private(set) var durationSeconds: Double = 0
    @Published public private(set) var errorMessage: String?
    @Published public private(set) var memoryAvailableMB: Int = 0

    /// Invoked on the main actor when capture reaches the 18 s safe KV limit and auto-finalizes.
    public var onClipAutoFinalized: ((DictationHistoryItem) -> Void)?

    // MARK: - Dependencies & State

    private let downloader: ModelDownloader
    private let audioCapture: AudioCaptureService
    private let executor = ANEInferenceExecutor()

    private var activeSettings: SharedSettings?
    private var liveLoopTask: Task<Void, Never>?
    private var isStopping = false
    private var lastStreamedSampleCount = 0
    private var lastFullASRTokenIDs: [Int] = []

    private static let liveRefreshNanoseconds: UInt64 = 300_000_000 // ~300 ms
    private static let minLiveStreamSamples = 4_800               // 0.30 s at 16 kHz
    private static let minFinalSamples = 1_600                    // 0.10 s at 16 kHz

    public init(
        downloader: ModelDownloader = ModelDownloader(),
        audioCapture: AudioCaptureService = AudioCaptureService()
    ) {
        self.downloader = downloader
        self.audioCapture = audioCapture
        self.memoryAvailableMB = MemoryMonitor.availableMemoryMB()
        configureAudioCallbacks()
    }

    // MARK: - Model Lifecycle

    /// Loads required on-device ANE models sequentially (`Qwen3-ASR-1.7B`, plus `Qwen3.5-0.8B` unless `asrOnlyMode`).
    public func prepareModels(settings: SharedSettings) async {
        guard downloader.isInstalled(.asr) else {
            errorMessage = "Qwen3-ASR-1.7B is not downloaded yet."
            phase = .error
            refreshMemory()
            return
        }

        let wasIdle = !phase.isActive
        if wasIdle {
            phase = .warmingUp
        }
        errorMessage = nil
        compileStatusMessage = "Preparing Neural Engine models…"

        let statusHandler: @Sendable (String) -> Void = { [weak self] message in
            Task { @MainActor [weak self] in
                self?.compileStatusMessage = message
            }
        }

        do {
            // Unload Tidy first when low-memory ASR-only mode is enabled.
            if settings.asrOnlyMode {
                await executor.unloadTidy()
                isTidyLoaded = false
            }

            let asrDir = downloader.modelDirectory(for: .asr)
            if !(await executor.isASRLoaded) {
                try await executor.loadASR(from: asrDir, onStatus: statusHandler)
            }
            isASRLoaded = await executor.isASRLoaded
            refreshMemory()

            if !settings.asrOnlyMode && downloader.isInstalled(.tidy) {
                let tidyDir = downloader.modelDirectory(for: .tidy)
                if !(await executor.isTidyLoaded) {
                    try await executor.loadTidy(from: tidyDir, onStatus: statusHandler)
                }
                isTidyLoaded = await executor.isTidyLoaded
                refreshMemory()
            } else if !settings.asrOnlyMode {
                isTidyLoaded = await executor.isTidyLoaded
            }

            compileStatusMessage = nil
            if wasIdle {
                phase = .idle
            }
        } catch {
            compileStatusMessage = nil
            errorMessage = error.localizedDescription
            phase = .error
            isASRLoaded = await executor.isASRLoaded
            isTidyLoaded = await executor.isTidyLoaded
            refreshMemory()
        }
    }

    /// Starts a warm background session using silent audio keep-alive so the keyboard can dictate without switching apps.
    public func startWarmSession(settings: SharedSettings) async {
        activeSettings = settings
        await prepareModels(settings: settings)
        guard isASRLoaded else {
            isWarm = false
            return
        }

        do {
            try audioCapture.startWarmKeepAlive(idleTimeoutMinutes: settings.warmSessionIdleMinutes)
            isWarm = true
            errorMessage = nil
        } catch {
            isWarm = false
            errorMessage = error.localizedDescription
        }
        refreshMemory()
    }

    /// Stops the silent background keep-alive loop (models remain loaded until `unloadModels()` is called).
    public func stopWarmSession() {
        audioCapture.stopWarmKeepAlive()
        isWarm = false
        refreshMemory()
    }

    /// Releases all CoreML, CoreAI, IOSurface, mmap, and cache allocations immediately.
    public func unloadModels() {
        liveLoopTask?.cancel()
        liveLoopTask = nil
        audioCapture.cancelRecording()
        audioCapture.stopWarmKeepAlive()
        isWarm = false
        audioLevel = 0
        isASRLoaded = false
        isTidyLoaded = false
        compileStatusMessage = nil
        if phase.isActive {
            phase = .idle
        }
        Task { [executor] in
            await executor.unloadAll()
            await MainActor.run { [weak self] in
                self?.refreshMemory()
            }
        }
    }

    // MARK: - Dictation Lifecycle

    /// Begins microphone capture and launches the ~300 ms live streaming ASR refresh loop.
    public func startDictation(settings: SharedSettings) async {
        guard phase != .listening else { return }
        activeSettings = settings
        errorMessage = nil
        isStopping = false

        let granted = await AudioCaptureService.requestMicrophonePermission()
        guard granted else {
            errorMessage = AudioCaptureError.permissionDenied.localizedDescription
            phase = .error
            return
        }

        await prepareModels(settings: settings)
        guard isASRLoaded else {
            return
        }

        await executor.resetASRStreamingCaches()
        rawTranscript = ""
        tidiedTranscript = ""
        finalText = ""
        detectedLanguage = ""
        alternatives = []
        lastASRMs = 0
        lastTidyMs = 0
        durationSeconds = 0
        audioLevel = 0
        lastStreamedSampleCount = 0
        lastFullASRTokenIDs = []

        do {
            try audioCapture.startRecording(maxClipSeconds: QwenASREngine.maxSafeAudioSeconds)
            phase = .listening
            startLiveStreamingLoop(settings: settings)
        } catch {
            errorMessage = error.localizedDescription
            phase = .error
        }
        refreshMemory()
    }

    /// Stops microphone capture, runs final ASR + optional Tidy cleanup, and returns a completed history entry.
    public func stopDictation(settings: SharedSettings) async -> DictationHistoryItem? {
        guard !isStopping else { return nil }
        guard phase == .listening || audioCapture.isRecording else { return nil }

        isStopping = true
        defer {
            isStopping = false
            refreshMemory()
        }

        let streamTask = liveLoopTask
        liveLoopTask = nil
        streamTask?.cancel()

        let samples = audioCapture.stopRecording()
        audioCapture.touchActivity()
        audioLevel = 0
        let clipDuration = Double(samples.count) / Double(QwenASREngine.sampleRate)
        durationSeconds = clipDuration

        if let streamTask {
            await streamTask.value
        }

        // Gate short or silent clips before running the decoder to prevent hallucinations.
        if samples.count < Self.minFinalSamples || AudioCaptureService.isSilent(samples) {
            rawTranscript = ""
            tidiedTranscript = ""
            finalText = ""
            alternatives = []
            phase = .idle
            return nil
        }

        phase = .transcribing
        errorMessage = nil

        let asrResult: ASRTranscriptionResult
        do {
            asrResult = try await executor.transcribe(
                samples: samples,
                language: settings.preferredLanguage,
                hotwords: settings.hotwords,
                draft: rawTranscript,
                draftTokenIDs: lastFullASRTokenIDs,
                includeAlternatives: true
            )
        } catch {
            errorMessage = error.localizedDescription
            phase = .error
            return nil
        }

        lastFullASRTokenIDs = asrResult.fullTokenIDs
        rawTranscript = asrResult.rawText
        detectedLanguage = asrResult.detectedLanguage
        alternatives = asrResult.alternatives
        lastASRMs = asrResult.totalMs

        if asrResult.rawText.isEmpty {
            tidiedTranscript = ""
            finalText = ""
            phase = .idle
            return nil
        }

        let preset = settings.activePreset
        let shouldTidy = !settings.asrOnlyMode &&
            settings.autoTidyEnabled &&
            preset.enabled &&
            downloader.isInstalled(.tidy)

        if shouldTidy {
            phase = .tidying
            do {
                if !(await executor.isTidyLoaded) {
                    let tidyDir = downloader.modelDirectory(for: .tidy)
                    try await executor.loadTidy(from: tidyDir, onStatus: { [weak self] msg in
                        Task { @MainActor [weak self] in
                            self?.compileStatusMessage = msg
                        }
                    })
                    isTidyLoaded = await executor.isTidyLoaded
                    compileStatusMessage = nil
                }
                let tidyResult = try await executor.tidy(rawTranscript: asrResult.rawText, preset: preset)
                tidiedTranscript = tidyResult.text
                finalText = tidyResult.text
                lastTidyMs = tidyResult.totalMs
            } catch {
                // Gracefully degrade to raw ASR text rather than discarding the user's speech.
                errorMessage = "Cleanup skipped: \(error.localizedDescription)"
                tidiedTranscript = ""
                finalText = asrResult.rawText
                lastTidyMs = 0
            }
        } else {
            tidiedTranscript = ""
            finalText = asrResult.rawText
            lastTidyMs = 0
        }

        phase = .ready
        return DictationHistoryItem(
            id: UUID(),
            createdAt: Date(),
            rawText: rawTranscript,
            finalText: finalText,
            language: detectedLanguage,
            presetID: preset.id,
            asrMs: lastASRMs,
            tidyMs: lastTidyMs,
            durationSeconds: clipDuration
        )
    }

    /// Aborts active capture and streaming inference cleanly without committing a transcript.
    public func cancelDictation() {
        liveLoopTask?.cancel()
        liveLoopTask = nil
        isStopping = false
        audioCapture.cancelRecording()
        audioCapture.touchActivity()
        audioLevel = 0
        lastFullASRTokenIDs = []
        compileStatusMessage = nil
        phase = .idle
        Task { [executor] in
            await executor.resetASRStreamingCaches()
        }
        refreshMemory()
    }

    /// Re-runs Tidy cleanup over an existing raw transcript with a new preset.
    public func reTidy(
        rawText: String,
        preset: PromptPreset,
        settings: SharedSettings
    ) async -> String {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        guard preset.enabled, !settings.asrOnlyMode, downloader.isInstalled(.tidy) else {
            tidiedTranscript = ""
            finalText = trimmed
            lastTidyMs = 0
            return trimmed
        }

        let previousPhase = phase
        phase = .tidying
        errorMessage = nil
        defer {
            if phase == .tidying {
                phase = previousPhase == .idle ? .ready : previousPhase
            }
            refreshMemory()
        }

        do {
            if !(await executor.isTidyLoaded) {
                let tidyDir = downloader.modelDirectory(for: .tidy)
                try await executor.loadTidy(from: tidyDir, onStatus: { [weak self] msg in
                    Task { @MainActor [weak self] in
                        self?.compileStatusMessage = msg
                    }
                })
                isTidyLoaded = await executor.isTidyLoaded
                compileStatusMessage = nil
            }
            let result = try await executor.tidy(rawTranscript: trimmed, preset: preset)
            tidiedTranscript = result.text
            finalText = result.text
            lastTidyMs = result.totalMs
            return result.text
        } catch {
            compileStatusMessage = nil
            errorMessage = "Cleanup failed: \(error.localizedDescription)"
            return trimmed
        }
    }

    // MARK: - Private Streaming & Audio Callbacks

    private func startLiveStreamingLoop(settings: SharedSettings) {
        liveLoopTask?.cancel()
        liveLoopTask = Task { [weak self] in
            guard let self else { return }
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: Self.liveRefreshNanoseconds)
                if Task.isCancelled { break }
                guard self.phase == .listening else { break }

                let snapshot = self.audioCapture.rollingSamples()
                self.durationSeconds = Double(snapshot.count) / Double(QwenASREngine.sampleRate)
                guard snapshot.count >= Self.minLiveStreamSamples,
                      snapshot.count > self.lastStreamedSampleCount else {
                    continue
                }
                if AudioCaptureService.isSilent(snapshot) {
                    continue
                }

                self.lastStreamedSampleCount = snapshot.count
                let previousDraft = self.rawTranscript
                let previousTokenIDs = self.lastFullASRTokenIDs
                do {
                    let partial = try await self.executor.transcribe(
                        samples: snapshot,
                        language: settings.preferredLanguage,
                        hotwords: settings.hotwords,
                        draft: previousDraft,
                        draftTokenIDs: previousTokenIDs,
                        includeAlternatives: false
                    )
                    if !Task.isCancelled && self.phase == .listening && !partial.rawText.isEmpty {
                        self.lastFullASRTokenIDs = partial.fullTokenIDs
                        self.rawTranscript = partial.rawText
                        self.finalText = partial.rawText
                        self.detectedLanguage = partial.detectedLanguage
                        self.lastASRMs = partial.totalMs
                    }
                } catch {
                    // Keep listening even if an intermediate streaming refresh fails.
                    continue
                }
            }
        }
    }

    private func configureAudioCallbacks() {
        audioCapture.onLevelUpdate = { [weak self] level in
            Task { @MainActor [weak self] in
                guard let self, self.phase == .listening else { return }
                self.audioLevel = level
            }
        }

        audioCapture.onMaxClipDurationReached = { [weak self] in
            Task { @MainActor [weak self] in
                guard let self,
                      self.phase == .listening,
                      let settings = self.activeSettings else {
                    return
                }
                // Auto-finalize cleanly before exceeding the 512-row ASR KV cache.
                if let item = await self.stopDictation(settings: settings) {
                    self.onClipAutoFinalized?(item)
                }
            }
        }

        audioCapture.onIdleTimeout = { [weak self] in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isWarm = false
                self.refreshMemory()
            }
        }

        audioCapture.onInterruption = { [weak self] began in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if began && self.phase == .listening {
                    self.cancelDictation()
                }
            }
        }
    }

    private func refreshMemory() {
        memoryAvailableMB = MemoryMonitor.availableMemoryMB()
    }
}
