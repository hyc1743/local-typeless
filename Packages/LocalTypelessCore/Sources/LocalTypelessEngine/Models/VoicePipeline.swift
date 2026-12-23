// SPDX-License-Identifier: Apache-2.0

import Combine
import Foundation
import LocalTypelessIPC

/// Coalesces audio-thread level updates onto the main queue so UI updates stay strictly in order without Task churn.
private final class LevelCoalescer: @unchecked Sendable {
    private let lock = NSLock()
    private var pending: Float = 0
    private var scheduled = false

    func push(_ value: Float, deliver: @escaping @MainActor (Float) -> Void) {
        let shouldSchedule = lock.withLock { () -> Bool in
            pending = value
            if scheduled {
                return false
            }
            scheduled = true
            return true
        }
        guard shouldSchedule else { return }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            let latest = self.lock.withLock { () -> Float in
                let value = self.pending
                self.scheduled = false
                return value
            }
            MainActor.assumeIsolated {
                deliver(latest)
            }
        }
    }

    func reset() {
        lock.withLock {
            pending = 0
            scheduled = false
        }
    }
}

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
    @Published public private(set) var lastOutcome: DictationOutcome?
    @Published public private(set) var lastCaptureStats: AudioCaptureStats?

    /// Invoked on the main actor when capture reaches the 18 s safe KV limit and auto-finalizes.
    public var onClipAutoFinalized: ((DictationHistoryItem) -> Void)?

    // MARK: - Dependencies & State

    private let downloader: ModelDownloader
    private let audioCapture: AudioCaptureService
    private let executor = ANEInferenceExecutor()
    private let levelCoalescer = LevelCoalescer()

    private var activeSettings: SharedSettings?
    private var liveLoopTask: Task<Void, Never>?
    private var isStopping = false
    private var sessionGeneration: Int = 0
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
            let msg = "Qwen3-ASR-1.7B is not downloaded yet."
            errorMessage = msg
            lastOutcome = DictationOutcome(kind: .failed, message: msg, detail: nil, timestamp: Date())
            phase = .error
            DiagnosticsLog.shared.warning("pipeline", msg)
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

        let ramStart = MemoryMonitor.availableMemoryMB()
        let loadStart = CFAbsoluteTimeGetCurrent()
        DiagnosticsLog.shared.info("pipeline", "prepareModels begin (asrOnly=\(settings.asrOnlyMode), freeRAM=\(ramStart)MB)")

        do {
            // Unload Tidy first when low-memory ASR-only mode is enabled.
            if settings.asrOnlyMode {
                await executor.unloadTidy()
                isTidyLoaded = false
            }

            let asrDir = downloader.modelDirectory(for: .asr)
            if !(await executor.isASRLoaded) {
                let t0 = CFAbsoluteTimeGetCurrent()
                try await executor.loadASR(from: asrDir, onStatus: statusHandler)
                let ms = Int((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                DiagnosticsLog.shared.info("pipeline", "ASR loaded in \(ms)ms (freeRAM=\(MemoryMonitor.availableMemoryMB())MB)")
            }
            isASRLoaded = await executor.isASRLoaded
            refreshMemory()

            if !settings.asrOnlyMode && downloader.isInstalled(.tidy) {
                let tidyDir = downloader.modelDirectory(for: .tidy)
                if !(await executor.isTidyLoaded) {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    try await executor.loadTidy(from: tidyDir, onStatus: statusHandler)
                    let ms = Int((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                    DiagnosticsLog.shared.info("pipeline", "Tidy loaded in \(ms)ms (freeRAM=\(MemoryMonitor.availableMemoryMB())MB)")
                }
                isTidyLoaded = await executor.isTidyLoaded
                refreshMemory()
            } else if !settings.asrOnlyMode {
                isTidyLoaded = await executor.isTidyLoaded
            }

            compileStatusMessage = nil
            if wasIdle && phase == .warmingUp {
                phase = .idle
            }
            let totalMs = Int((CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0)
            DiagnosticsLog.shared.info("pipeline", "prepareModels complete in \(totalMs)ms (asr=\(isASRLoaded), tidy=\(isTidyLoaded), freeRAM=\(MemoryMonitor.availableMemoryMB())MB)")
        } catch {
            compileStatusMessage = nil
            let detail = Self.formatError(error)
            DiagnosticsLog.shared.error("pipeline", "prepareModels failed: \(detail) (freeRAM=\(MemoryMonitor.availableMemoryMB())MB)")
            errorMessage = error.localizedDescription
            lastOutcome = DictationOutcome(kind: .failed, message: "Model load failed", detail: detail, timestamp: Date())
            phase = .error
            isASRLoaded = await executor.isASRLoaded
            isTidyLoaded = await executor.isTidyLoaded
            refreshMemory()
        }
    }

    /// Applies `asrOnlyMode` immediately — unloading the Tidy model right away when enabled.
    public func applyASROnlyMode(_ enabled: Bool) async {
        activeSettings?.asrOnlyMode = enabled
        if enabled {
            await executor.unloadTidy()
            isTidyLoaded = false
            DiagnosticsLog.shared.info("pipeline", "ASR-only mode enabled — unloaded Tidy (freeRAM=\(MemoryMonitor.availableMemoryMB())MB)")
        } else {
            DiagnosticsLog.shared.info("pipeline", "ASR-only mode disabled (tidyInstalled=\(downloader.isInstalled(.tidy)), tidyLoaded=\(isTidyLoaded))")
        }
        refreshMemory()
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
            DiagnosticsLog.shared.info("pipeline", "Warm session started (idleTimeout=\(settings.warmSessionIdleMinutes)m, freeRAM=\(MemoryMonitor.availableMemoryMB())MB)")
        } catch {
            isWarm = false
            let detail = Self.formatError(error)
            errorMessage = error.localizedDescription
            lastOutcome = DictationOutcome(kind: .failed, message: "Warm session failed", detail: detail, timestamp: Date())
            DiagnosticsLog.shared.error("pipeline", "Warm session failed: \(detail)")
        }
        refreshMemory()
    }

    /// Stops the silent background keep-alive loop (models remain loaded until `unloadModels()` is called).
    public func stopWarmSession() {
        audioCapture.stopWarmKeepAlive()
        isWarm = false
        DiagnosticsLog.shared.info("pipeline", "Warm session stopped (freeRAM=\(MemoryMonitor.availableMemoryMB())MB)")
        refreshMemory()
    }

    /// Releases all CoreML, CoreAI, IOSurface, mmap, and cache allocations immediately.
    public func unloadModels() {
        sessionGeneration &+= 1
        isStopping = false
        liveLoopTask?.cancel()
        liveLoopTask = nil
        levelCoalescer.reset()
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
        DiagnosticsLog.shared.info("pipeline", "Unloading all models (freeRAM before=\(MemoryMonitor.availableMemoryMB())MB)")
        Task { [executor] in
            await executor.unloadAll()
            await MainActor.run { [weak self] in
                self?.refreshMemory()
                DiagnosticsLog.shared.info("pipeline", "All models unloaded (freeRAM after=\(MemoryMonitor.availableMemoryMB())MB)")
            }
        }
    }

    // MARK: - Dictation Lifecycle

    /// Begins microphone capture and launches the ~300 ms live streaming ASR refresh loop.
    public func startDictation(settings: SharedSettings) async {
        guard !isStopping else { return }
        guard phase == .idle || phase == .ready || phase == .error else { return }

        sessionGeneration &+= 1
        let generation = sessionGeneration
        activeSettings = settings
        errorMessage = nil
        lastOutcome = nil
        lastCaptureStats = nil
        levelCoalescer.reset()

        let granted = await AudioCaptureService.requestMicrophonePermission()
        guard sessionGeneration == generation else { return }
        guard granted else {
            let msg = AudioCaptureError.permissionDenied.localizedDescription
            errorMessage = msg
            lastOutcome = DictationOutcome(
                kind: .failed,
                message: msg,
                detail: "Enable Microphone access in iOS Settings.",
                timestamp: Date()
            )
            phase = .error
            DiagnosticsLog.shared.warning("pipeline", msg)
            return
        }

        // Skip `prepareModels` when required models are already loaded to avoid `.warmingUp` flicker.
        let asrReady = await executor.isASRLoaded
        let tidyLoadedNow = await executor.isTidyLoaded
        guard sessionGeneration == generation else { return }

        if settings.asrOnlyMode && tidyLoadedNow {
            await applyASROnlyMode(true)
            guard sessionGeneration == generation else { return }
        }

        let needsTidyLoad = !settings.asrOnlyMode && downloader.isInstalled(.tidy) && !tidyLoadedNow
        if !asrReady || needsTidyLoad {
            await prepareModels(settings: settings)
            guard sessionGeneration == generation else { return }
            guard isASRLoaded else { return }
        } else {
            isASRLoaded = true
            isTidyLoaded = tidyLoadedNow
        }

        await executor.resetASRStreamingCaches()
        guard sessionGeneration == generation else { return }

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
            DiagnosticsLog.shared.info(
                "pipeline",
                "Dictation started (gen=\(generation), lang=\(settings.preferredLanguage), asrOnly=\(settings.asrOnlyMode), autoTidy=\(settings.autoTidyEnabled), preset=\(settings.activePreset.id), freeRAM=\(MemoryMonitor.availableMemoryMB())MB)"
            )
            startLiveStreamingLoop(settings: settings, generation: generation)
        } catch {
            let detail = Self.formatError(error)
            errorMessage = error.localizedDescription
            lastOutcome = DictationOutcome(
                kind: .failed,
                message: "Failed to start recording",
                detail: detail,
                timestamp: Date()
            )
            phase = .error
            DiagnosticsLog.shared.error("pipeline", "startRecording failed: \(detail)")
        }
        refreshMemory()
    }

    /// Stops microphone capture, runs final ASR + optional Tidy cleanup, and returns a completed history entry.
    public func stopDictation(settings: SharedSettings) async -> DictationHistoryItem? {
        guard !isStopping else { return nil }
        guard phase == .listening || audioCapture.isRecording else { return nil }

        let generation = sessionGeneration
        isStopping = true
        defer {
            if sessionGeneration == generation {
                isStopping = false
            }
            refreshMemory()
        }

        let streamTask = liveLoopTask
        liveLoopTask = nil
        streamTask?.cancel()

        let (samples, stats) = audioCapture.stopRecordingWithStats()
        lastCaptureStats = stats
        audioCapture.touchActivity()
        audioLevel = 0
        levelCoalescer.reset()
        durationSeconds = stats.durationSeconds

        // Switch immediately to `.transcribing` before awaiting stream shutdown so UI responds instantly.
        phase = .transcribing
        errorMessage = nil

        DiagnosticsLog.shared.info(
            "audio",
            "Capture stopped: taps=\(stats.tapCallbackCount) samples=\(stats.capturedSampleCount) dur=\(String(format: "%.2f", stats.durationSeconds))s rms=\(String(format: "%.5f", stats.rms)) maxWinRMS=\(String(format: "%.5f", stats.maxWindowRMS)) peak=\(String(format: "%.5f", stats.peak)) routes=\(stats.routeChangeCount)(\(stats.lastRouteReason)) convErrs=\(stats.conversionErrorCount) lastConvErr=\(stats.lastConversionError ?? "none") fmt=\(stats.inputFormatDescription)"
        )

        if let streamTask {
            await streamTask.value
        }
        guard sessionGeneration == generation else { return nil }

        // Surface explicit diagnostics for every empty/short/quiet exit instead of silently returning nil.
        if stats.capturedSampleCount == 0 {
            let convSuffix = stats.lastConversionError.map { " (\($0))" } ?? ""
            let detail = "taps=\(stats.tapCallbackCount), routes=\(stats.routeChangeCount) (\(stats.lastRouteReason)), convErrs=\(stats.conversionErrorCount)\(convSuffix), fmt=\(stats.inputFormatDescription)"
            let msg = "No audio received from microphone"
            clearTranscriptState()
            errorMessage = msg
            lastOutcome = DictationOutcome(kind: .noAudioReceived, message: msg, detail: detail, timestamp: Date())
            phase = .idle
            DiagnosticsLog.shared.warning("pipeline", "\(msg): \(detail)")
            return nil
        }

        if samples.count < Self.minFinalSamples {
            let durationMs = Int((stats.durationSeconds * 1000.0).rounded())
            let msg = "Recording too short (\(durationMs) ms)"
            let detail = "samples=\(samples.count) (min \(Self.minFinalSamples)), taps=\(stats.tapCallbackCount), peak=\(String(format: "%.4f", stats.peak)), maxWinRMS=\(String(format: "%.4f", stats.maxWindowRMS))"
            clearTranscriptState()
            errorMessage = msg
            lastOutcome = DictationOutcome(kind: .tooShort, message: msg, detail: detail, timestamp: Date())
            phase = .idle
            DiagnosticsLog.shared.info("pipeline", "\(msg): \(detail)")
            return nil
        }

        if AudioCaptureService.isSilent(samples) {
            let msg = "Audio too quiet — no speech detected"
            let detail = "dur=\(String(format: "%.2f", stats.durationSeconds))s, peak=\(String(format: "%.4f", stats.peak)), maxWinRMS=\(String(format: "%.4f", stats.maxWindowRMS)), rms=\(String(format: "%.4f", stats.rms)), threshold=\(AudioCaptureService.defaultSilenceThreshold)"
            clearTranscriptState()
            errorMessage = msg
            lastOutcome = DictationOutcome(kind: .tooQuiet, message: msg, detail: detail, timestamp: Date())
            phase = .idle
            DiagnosticsLog.shared.info("pipeline", "\(msg): \(detail)")
            return nil
        }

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
            guard sessionGeneration == generation else { return nil }
            let detail = Self.formatError(error)
            errorMessage = error.localizedDescription
            lastOutcome = DictationOutcome(kind: .failed, message: "Transcription failed", detail: detail, timestamp: Date())
            phase = .error
            DiagnosticsLog.shared.error("pipeline", "Final ASR failed: \(detail)")
            return nil
        }

        guard sessionGeneration == generation else { return nil }

        lastFullASRTokenIDs = asrResult.fullTokenIDs
        rawTranscript = asrResult.rawText
        detectedLanguage = asrResult.detectedLanguage
        alternatives = asrResult.alternatives
        lastASRMs = asrResult.totalMs

        let tokenPrefix = asrResult.rawOutputTokenIDs.prefix(12).map(String.init).joined(separator: ",")
        DiagnosticsLog.shared.info(
            "asr",
            "Final ASR: chars=\(asrResult.rawText.count) lang=\(asrResult.detectedLanguage.isEmpty ? "none" : asrResult.detectedLanguage) total=\(asrResult.totalMs)ms enc=\(asrResult.encoderMs)ms dec=\(asrResult.decoderMs)ms rawTokens=\(asrResult.rawOutputTokenIDs.count)[\(tokenPrefix)] nonFinite=\(asrResult.hadNonFiniteLogits)"
        )

        if asrResult.rawText.isEmpty {
            let msg = "No speech recognized by ASR"
            let detail = "dur=\(String(format: "%.2f", stats.durationSeconds))s, asr=\(asrResult.totalMs)ms (enc=\(asrResult.encoderMs)ms, dec=\(asrResult.decoderMs)ms), lang=\(asrResult.detectedLanguage.isEmpty ? "none" : asrResult.detectedLanguage), rawTokens=\(asrResult.rawOutputTokenIDs.count) [\(tokenPrefix)], nonFinite=\(asrResult.hadNonFiniteLogits)"
            tidiedTranscript = ""
            finalText = ""
            errorMessage = msg
            lastOutcome = DictationOutcome(kind: .emptyASR, message: msg, detail: detail, timestamp: Date())
            phase = .idle
            DiagnosticsLog.shared.warning("pipeline", "\(msg): \(detail)")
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
                    guard sessionGeneration == generation else { return nil }
                    let tidyDir = downloader.modelDirectory(for: .tidy)
                    let t0 = CFAbsoluteTimeGetCurrent()
                    try await executor.loadTidy(from: tidyDir, onStatus: { [weak self] msg in
                        Task { @MainActor [weak self] in
                            self?.compileStatusMessage = msg
                        }
                    })
                    guard sessionGeneration == generation else { return nil }
                    isTidyLoaded = await executor.isTidyLoaded
                    compileStatusMessage = nil
                    let loadMs = Int((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                    DiagnosticsLog.shared.info("pipeline", "Lazy Tidy load complete in \(loadMs)ms (freeRAM=\(MemoryMonitor.availableMemoryMB())MB)")
                }
                let tidyResult = try await executor.tidy(rawTranscript: asrResult.rawText, preset: preset)
                guard sessionGeneration == generation else { return nil }

                let trimmedTidy = tidyResult.text.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmedTidy.isEmpty {
                    let fallback = asrResult.rawText.trimmingCharacters(in: .whitespacesAndNewlines)
                    DiagnosticsLog.shared.warning("pipeline", "Tidy returned empty string without throwing — falling back to raw ASR transcript.")
                    tidiedTranscript = ""
                    finalText = fallback
                    lastTidyMs = tidyResult.totalMs
                } else {
                    tidiedTranscript = tidyResult.text
                    finalText = tidyResult.text
                    lastTidyMs = tidyResult.totalMs
                }
            } catch {
                guard sessionGeneration == generation else { return nil }
                compileStatusMessage = nil
                let detail = Self.formatError(error)
                DiagnosticsLog.shared.warning("pipeline", "Tidy failed — falling back to raw ASR: \(detail)")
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

        lastOutcome = DictationOutcome(
            kind: .success,
            message: "Dictation complete",
            detail: "\(String(format: "%.2f", stats.durationSeconds))s · ASR \(lastASRMs)ms · Tidy \(lastTidyMs)ms",
            timestamp: Date()
        )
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
            durationSeconds: stats.durationSeconds
        )
    }

    /// Aborts active capture and streaming inference cleanly without committing a transcript.
    public func cancelDictation() {
        sessionGeneration &+= 1
        liveLoopTask?.cancel()
        liveLoopTask = nil
        isStopping = false
        levelCoalescer.reset()
        audioCapture.cancelRecording()
        audioCapture.touchActivity()
        audioLevel = 0
        clearTranscriptState()
        lastASRMs = 0
        lastTidyMs = 0
        durationSeconds = 0
        lastFullASRTokenIDs = []
        compileStatusMessage = nil
        errorMessage = nil
        lastOutcome = DictationOutcome(
            kind: .cancelled,
            message: "Dictation cancelled",
            detail: nil,
            timestamp: Date()
        )
        phase = .idle
        DiagnosticsLog.shared.info("pipeline", "Dictation cancelled (gen=\(sessionGeneration)).")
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
                let t0 = CFAbsoluteTimeGetCurrent()
                try await executor.loadTidy(from: tidyDir, onStatus: { [weak self] msg in
                    Task { @MainActor [weak self] in
                        self?.compileStatusMessage = msg
                    }
                })
                isTidyLoaded = await executor.isTidyLoaded
                compileStatusMessage = nil
                let loadMs = Int((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                DiagnosticsLog.shared.info("pipeline", "reTidy lazy load complete in \(loadMs)ms")
            }
            let result = try await executor.tidy(rawTranscript: trimmed, preset: preset)
            let cleaned = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if cleaned.isEmpty {
                DiagnosticsLog.shared.warning("pipeline", "reTidy returned empty text — keeping raw transcript.")
                tidiedTranscript = ""
                finalText = trimmed
                lastTidyMs = result.totalMs
                return trimmed
            }
            tidiedTranscript = result.text
            finalText = result.text
            lastTidyMs = result.totalMs
            DiagnosticsLog.shared.info("pipeline", "reTidy complete in \(result.totalMs)ms (preset=\(preset.id))")
            return result.text
        } catch {
            compileStatusMessage = nil
            let detail = Self.formatError(error)
            DiagnosticsLog.shared.error("pipeline", "reTidy failed: \(detail)")
            errorMessage = "Cleanup failed: \(error.localizedDescription)"
            return trimmed
        }
    }

    // MARK: - Private Streaming & Audio Callbacks

    private func clearTranscriptState() {
        rawTranscript = ""
        tidiedTranscript = ""
        finalText = ""
        detectedLanguage = ""
        alternatives = []
    }

    private func startLiveStreamingLoop(settings: SharedSettings, generation: Int) {
        liveLoopTask?.cancel()
        liveLoopTask = Task { [weak self] in
            guard let self else { return }
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: Self.liveRefreshNanoseconds)
                if Task.isCancelled { break }
                guard self.sessionGeneration == generation, self.phase == .listening else { break }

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
                    if !Task.isCancelled &&
                        self.sessionGeneration == generation &&
                        self.phase == .listening &&
                        !partial.rawText.isEmpty {
                        self.lastFullASRTokenIDs = partial.fullTokenIDs
                        self.rawTranscript = partial.rawText
                        self.finalText = partial.rawText
                        self.detectedLanguage = partial.detectedLanguage
                        self.lastASRMs = partial.totalMs
                    }
                } catch {
                    DiagnosticsLog.shared.warning("asr", "Streaming ASR pass failed: \(Self.formatError(error))")
                    continue
                }
            }
        }
    }

    private func configureAudioCallbacks() {
        audioCapture.onLevelUpdate = { [weak self, levelCoalescer] level in
            levelCoalescer.push(level) { [weak self] latest in
                guard let self, self.phase == .listening else { return }
                self.audioLevel = latest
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
                DiagnosticsLog.shared.info("pipeline", "Warm session idle timeout fired.")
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

    private static func formatError(_ error: Error) -> String {
        let ns = error as NSError
        return "\(ns.domain)(\(ns.code)): \(error.localizedDescription)"
    }
}
