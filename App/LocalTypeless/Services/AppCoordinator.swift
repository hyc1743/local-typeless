import Combine
import Darwin
import Foundation
import LocalTypelessEngine
import LocalTypelessIPC
import SwiftUI
import UIKit

/// Central @MainActor coordinator bridging `VoicePipeline`, `ModelDownloader`, `DictationBridge`,
/// Live Activities, and SwiftUI views.
@MainActor
final class AppCoordinator: ObservableObject {
    enum Tab: String, CaseIterable, Identifiable {
        case dictate
        case models
        case settings

        var id: String { rawValue }

        var title: String {
            switch self {
            case .dictate: return "Dictate"
            case .models: return "Models"
            case .settings: return "Settings"
            }
        }

        var systemImage: String {
            switch self {
            case .dictate: return "mic.fill"
            case .models: return "arrow.down.circle.fill"
            case .settings: return "slider.horizontal.3"
            }
        }
    }

    private enum PendingURLAction {
        case dictate
        case stop
    }

    private struct PipelineSnapshot: Equatable {
        let phase: DictationPhase
        let isWarm: Bool
        let isASRLoaded: Bool
        let isTidyLoaded: Bool
        let compileStatusMessage: String?
        let rawTranscript: String
        let tidiedTranscript: String
        let finalText: String
        let detectedLanguage: String
        let lastASRMs: Int
        let lastTidyMs: Int
        let errorMessage: String?
        let lastOutcome: DictationOutcome?
        let memoryAvailableMB: Int
        let alternatives: [[WordAlternative]]
    }

    // MARK: - Subsystems

    let bridge = DictationBridge()
    let pipeline = VoicePipeline()
    let downloader = ModelDownloader()
    private let liveActivity = LiveActivityManager.shared

    // MARK: - Published App State

    @Published var selectedTab: Tab = .dictate
    @Published var shouldOpenDiagnosticsLog = false
    @Published var settings: SharedSettings
    @Published var history: [DictationHistoryItem] = []

    @Published var activeSessionID: String = ""
    @Published var showRawComparison: Bool
    @Published var displayedText: String = ""
    @Published var activeAlternatives: [[WordAlternative]] = []
    @Published var lastOutcome: DictationOutcome?
    @Published var toastMessage: String?
    @Published var isShowingOnboarding: Bool

    // Model installation & download states
    @Published var installedModels: Set<ModelKind> = []
    @Published var installedBytes: [ModelKind: Int64] = [:]
    @Published var downloadProgress: [ModelKind: DownloadProgress] = [:]
    @Published var pausedDownloads: Set<ModelKind> = []
    @Published var availableDiskBytes: Int64 = 0
    @Published var cacheStatusMessage: String?

    // Warm session countdown & diagnostics
    @Published var warmRemainingSeconds: Int?
    @Published var appGroupStatus: AppGroupStatus
    @Published var availableMemoryMB: Int = 0
    @Published var keyboardHeartbeat: KeyboardHeartbeat?

    private var cancellables = Set<AnyCancellable>()
    private var commandObserver: DarwinNotificationToken?
    private var downloadTasks: [ModelKind: Task<Void, Never>] = [:]
    private var downloadTaskIDs: [ModelKind: UUID] = [:]
    private var heartbeatTimer: Timer?
    private var toastClearTask: Task<Void, Never>?
    private var warmExpiresAt: Date?
    private var recordingStartedAt: Date?
    private var lastHandledCommandID: String?
    private var lastRecordedHistoryID: UUID?
    private var lastPublishedStateAt: Date = .distantPast
    private var lastUIForwardAt: Date = .distantPast
    private var lastLiveActivityUpdateAt: Date = .distantPast
    private var lastPipelineSnapshot: PipelineSnapshot?
    private var lastSyncedAlternatives: [[WordAlternative]] = []
    private var pendingURLAction: PendingURLAction?
    private var currentScenePhase: ScenePhase = .active

    private static let onboardingKey = "localtypeless.onboarding.completed"
    private static let uiThrottleInterval: TimeInterval = 0.11       // ~9 Hz for audioLevel updates
    private static let stateThrottleInterval: TimeInterval = 0.125   // ~8 Hz for IPC writes
    private static let liveActivityThrottleInterval: TimeInterval = 1.0

    // MARK: - Init

    init() {
        let initialSettings = bridge.readSettings() ?? SharedSettings()
        self.settings = initialSettings
        self.showRawComparison = initialSettings.showRawComparison
        self.history = bridge.readHistory()
        self.appGroupStatus = bridge.appGroupStatus
        self.keyboardHeartbeat = bridge.readKeyboardHeartbeat()
        self.availableMemoryMB = MemoryMonitor.availableMemoryMB()
        self.isShowingOnboarding = !UserDefaults.standard.bool(forKey: Self.onboardingKey)

        refreshStorageState()
        bindPipeline()
        observeCommands()
        drainPendingCommandIfFresh()
        startHeartbeatTimer()
        publishBridgeState(force: true)

        DiagnosticsLog.shared.info(
            "app",
            "Launched \(Self.appVersionLabel()) · iOS \(UIDevice.current.systemVersion) · \(Self.deviceModelIdentifier()) · group=\(appGroupStatus.source.rawValue)(\(appGroupStatus.isAvailable ? "ok" : "unavailable")) · freeRAM=\(availableMemoryMB)MB · freeDisk=\(String(format: "%.2f", Double(availableDiskBytes) / 1e9))GB · asr=\(isASRInstalled) · tidy=\(isTidyInstalled)"
        )
    }

    // MARK: - Computed Properties

    var allPresets: [PromptPreset] {
        settings.allPresets
    }

    var selectedPreset: PromptPreset {
        settings.activePreset
    }

    var isASRInstalled: Bool {
        installedModels.contains(.asr)
    }

    var isTidyInstalled: Bool {
        installedModels.contains(.tidy)
    }

    var canStartDictation: Bool {
        isASRInstalled
    }

    var diskSpaceIsLow: Bool {
        availableDiskBytes > 0 && availableDiskBytes < ModelDownloader.recommendedFreeDiskBytes
    }

    var elapsedRecordingSeconds: Double {
        guard let start = recordingStartedAt, pipeline.phase == .listening else {
            return pipeline.durationSeconds
        }
        return Date().timeIntervalSince(start)
    }

    // MARK: - Pipeline Binding

    private func bindPipeline() {
        pipeline.onClipAutoFinalized = { [weak self] item in
            self?.recordCompletedItem(item)
        }

        lastPipelineSnapshot = capturePipelineSnapshot()

        pipeline.objectWillChange
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in
                guard let self else { return }
                let now = Date()
                let snapshot = self.capturePipelineSnapshot()
                let semanticChanged = snapshot != self.lastPipelineSnapshot

                self.syncFromPipeline(snapshot: snapshot)

                if semanticChanged {
                    self.lastPipelineSnapshot = snapshot
                    self.lastUIForwardAt = now
                    self.objectWillChange.send()
                    self.publishBridgeState(force: true)
                    self.syncLiveActivity(force: true)
                } else if now.timeIntervalSince(self.lastUIForwardAt) >= Self.uiThrottleInterval {
                    self.lastUIForwardAt = now
                    self.objectWillChange.send()
                    self.publishBridgeState(force: false)
                    self.syncLiveActivity(force: false)
                }
            }
            .store(in: &cancellables)
    }

    private func capturePipelineSnapshot() -> PipelineSnapshot {
        PipelineSnapshot(
            phase: pipeline.phase,
            isWarm: pipeline.isWarm,
            isASRLoaded: pipeline.isASRLoaded,
            isTidyLoaded: pipeline.isTidyLoaded,
            compileStatusMessage: pipeline.compileStatusMessage,
            rawTranscript: pipeline.rawTranscript,
            tidiedTranscript: pipeline.tidiedTranscript,
            finalText: pipeline.finalText,
            detectedLanguage: pipeline.detectedLanguage,
            lastASRMs: pipeline.lastASRMs,
            lastTidyMs: pipeline.lastTidyMs,
            errorMessage: pipeline.errorMessage,
            lastOutcome: pipeline.lastOutcome,
            memoryAvailableMB: pipeline.memoryAvailableMB,
            alternatives: pipeline.alternatives
        )
    }

    private func syncFromPipeline(snapshot: PipelineSnapshot) {
        let nextText: String? = {
            if !snapshot.finalText.isEmpty { return snapshot.finalText }
            if !snapshot.tidiedTranscript.isEmpty { return snapshot.tidiedTranscript }
            if !snapshot.rawTranscript.isEmpty { return snapshot.rawTranscript }
            return nil
        }()
        if let nextText, displayedText != nextText {
            displayedText = nextText
        }

        if snapshot.alternatives != lastSyncedAlternatives {
            lastSyncedAlternatives = snapshot.alternatives
            activeAlternatives = snapshot.alternatives
        }

        if lastOutcome != snapshot.lastOutcome {
            lastOutcome = snapshot.lastOutcome
        }

        if snapshot.memoryAvailableMB > 0 && availableMemoryMB != snapshot.memoryAvailableMB {
            availableMemoryMB = snapshot.memoryAvailableMB
        }
    }

    // MARK: - Onboarding & Scene Lifecycle

    func completeOnboarding() {
        UserDefaults.standard.set(true, forKey: Self.onboardingKey)
        isShowingOnboarding = false
        flushPendingURLActionIfReady()
    }

    func handleScenePhaseChange(_ phase: ScenePhase) {
        currentScenePhase = phase
        if phase == .active {
            keyboardHeartbeat = bridge.readKeyboardHeartbeat()
            flushPendingURLActionIfReady()
        }
    }

    // MARK: - URL Scheme Handling

    func handleOpenURL(_ url: URL) {
        guard url.scheme?.lowercased() == SharedConstants.urlScheme else { return }

        DiagnosticsLog.shared.info("app", "handleOpenURL: \(url.absoluteString) (onboarding=\(isShowingOnboarding), scene=\(currentScenePhase), appState=\(UIApplication.shared.applicationState.rawValue))")

        switch url.host?.lowercased() {
        case "dictate":
            selectedTab = .dictate
            if shouldDeferAudioURLAction() {
                pendingURLAction = .dictate
                return
            }
            Task {
                if pipeline.phase != .listening {
                    await startDictation()
                }
            }
        case "stop":
            selectedTab = .dictate
            if shouldDeferAudioURLAction() {
                pendingURLAction = .stop
                return
            }
            Task {
                if pipeline.phase == .listening {
                    await stopDictation()
                }
            }
        case "settings":
            selectedTab = .settings
        case "models":
            selectedTab = .models
        case "diagnostics":
            openDiagnosticsLog()
        default:
            break
        }
    }

    private func shouldDeferAudioURLAction() -> Bool {
        isShowingOnboarding || currentScenePhase != .active || UIApplication.shared.applicationState != .active
    }

    private func flushPendingURLActionIfReady() {
        guard let action = pendingURLAction, !shouldDeferAudioURLAction() else { return }
        pendingURLAction = nil
        switch action {
        case .dictate:
            Task {
                if pipeline.phase != .listening {
                    await startDictation()
                }
            }
        case .stop:
            Task {
                if pipeline.phase == .listening {
                    await stopDictation()
                }
            }
        }
    }

    func openDiagnosticsLog() {
        refreshDiagnostics()
        selectedTab = .settings
        shouldOpenDiagnosticsLog = true
    }

    // MARK: - Settings & Presets

    func updateSettings(_ mutate: (inout SharedSettings) -> Void) {
        mutate(&settings)
        showRawComparison = settings.showRawComparison
        bridge.writeSettings(settings)
        publishBridgeState(force: true)
    }

    func setASROnlyMode(_ enabled: Bool) {
        updateSettings { $0.asrOnlyMode = enabled }
        DiagnosticsLog.shared.info("app", "ASR-only mode set to \(enabled)")
        Task {
            await pipeline.applyASROnlyMode(enabled)
            availableMemoryMB = MemoryMonitor.availableMemoryMB()
            publishBridgeState(force: true)
            syncLiveActivity(force: true)
        }
    }

    func selectPreset(_ preset: PromptPreset, reTidyIfAvailable: Bool = true) {
        settings.selectedPresetID = preset.id
        bridge.writeSettings(settings)
        publishBridgeState(force: true)

        if reTidyIfAvailable,
           !pipeline.rawTranscript.isEmpty,
           pipeline.phase != .listening,
           pipeline.phase != .transcribing,
           pipeline.phase != .tidying {
            Task {
                await reTidyCurrentTranscript(with: preset)
            }
        }
    }

    func addCustomPreset(name: String, subtitle: String, prefixText: String) {
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanSubtitle = subtitle.trimmingCharacters(in: .whitespacesAndNewlines)
        var cleanPrefix = prefixText
        if !cleanPrefix.isEmpty && !cleanPrefix.hasSuffix("\n") {
            cleanPrefix.append("\n")
        }
        let preset = PromptPreset(
            id: "custom_\(UUID().uuidString.prefix(8))",
            name: cleanName,
            localizedSubtitle: cleanSubtitle,
            prefixText: cleanPrefix,
            isBuiltIn: false,
            enabled: true
        )
        updateSettings {
            $0.customPrompts.append(preset)
            $0.selectedPresetID = preset.id
        }
        showToast("Saved & selected \"\(preset.name)\"")
    }

    func updateCustomPreset(id: String, name: String, subtitle: String, prefixText: String) {
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanSubtitle = subtitle.trimmingCharacters(in: .whitespacesAndNewlines)
        var cleanPrefix = prefixText
        if !cleanPrefix.isEmpty && !cleanPrefix.hasSuffix("\n") {
            cleanPrefix.append("\n")
        }
        updateSettings {
            guard let index = $0.customPrompts.firstIndex(where: { $0.id == id }) else { return }
            $0.customPrompts[index].name = cleanName
            $0.customPrompts[index].localizedSubtitle = cleanSubtitle
            $0.customPrompts[index].prefixText = cleanPrefix
        }
        showToast("Updated \"\(cleanName)\"")
    }

    func deleteCustomPreset(id: String) {
        updateSettings {
            $0.customPrompts.removeAll { $0.id == id }
            if $0.selectedPresetID == id {
                $0.selectedPresetID = PromptPreset.defaultID
            }
        }
    }

    // MARK: - Dictation Lifecycle

    func toggleDictation() {
        Task {
            switch pipeline.phase {
            case .listening:
                await stopDictation()
            case .transcribing, .tidying, .warmingUp:
                break
            default:
                await startDictation()
            }
        }
    }

    func prepareModelsIfNeeded() async {
        refreshStorageState()
        guard isASRInstalled else {
            selectedTab = .models
            showToast("Download Qwen3-ASR first")
            return
        }
        await pipeline.prepareModels(settings: settings)
        availableMemoryMB = MemoryMonitor.availableMemoryMB()
        publishBridgeState(force: true)
    }

    func toggleWarmSession() {
        Task {
            if pipeline.isWarm {
                pipeline.stopWarmSession()
                warmExpiresAt = nil
                warmRemainingSeconds = nil
                liveActivity.end(immediately: true)
                showToast("Warm session paused")
            } else {
                guard isASRInstalled else {
                    selectedTab = .models
                    showToast("Download Qwen3-ASR first")
                    return
                }
                await pipeline.startWarmSession(settings: settings)
                if pipeline.isWarm {
                    resetWarmDeadline()
                    showToast("ANE warm — keyboard stays in-app")
                }
            }
            availableMemoryMB = MemoryMonitor.availableMemoryMB()
            publishBridgeState(force: true)
            syncLiveActivity(force: true)
        }
    }

    func startDictation() async {
        guard !pipeline.phase.isActive else { return }
        refreshStorageState()
        guard isASRInstalled else {
            selectedTab = .models
            showToast("Download Qwen3-ASR in Models tab first")
            return
        }

        activeSessionID = UUID().uuidString
        recordingStartedAt = Date()
        displayedText = ""
        activeAlternatives = []
        lastSyncedAlternatives = []
        lastOutcome = nil
        lastRecordedHistoryID = nil
        resetWarmDeadline()

        await pipeline.startDictation(settings: settings)
        lastOutcome = pipeline.lastOutcome
        availableMemoryMB = MemoryMonitor.availableMemoryMB()
        publishBridgeState(force: true)
        syncLiveActivity(force: true)
    }

    func stopDictation() async {
        let item = await pipeline.stopDictation(settings: settings)
        lastOutcome = pipeline.lastOutcome
        availableMemoryMB = MemoryMonitor.availableMemoryMB()

        if let item {
            recordCompletedItem(item)
        } else {
            recordingStartedAt = nil
            resetWarmDeadline()
            if !pipeline.finalText.isEmpty {
                displayedText = pipeline.finalText
                if settings.autoCopyInApp {
                    UIPasteboard.general.string = pipeline.finalText
                    showToast("Copied to clipboard")
                }
            } else if pipeline.rawTranscript.isEmpty {
                displayedText = ""
            }
            publishBridgeState(force: true)
            syncLiveActivity(force: true)
        }
    }

    private func recordCompletedItem(_ item: DictationHistoryItem) {
        recordingStartedAt = nil
        resetWarmDeadline()
        lastRecordedHistoryID = item.id
        lastOutcome = pipeline.lastOutcome

        if history.first?.id != item.id {
            history.insert(item, at: 0)
            if history.count > SharedConstants.maxHistoryItems {
                history = Array(history.prefix(SharedConstants.maxHistoryItems))
            }
            bridge.writeHistory(history)
        }

        displayedText = item.finalText
        activeAlternatives = pipeline.alternatives
        lastSyncedAlternatives = pipeline.alternatives
        if settings.autoCopyInApp && !item.finalText.isEmpty {
            UIPasteboard.general.string = item.finalText
            showToast("Copied to clipboard")
        }

        publishBridgeState(force: true)
        syncLiveActivity(force: true)
    }

    func cancelDictation() {
        pipeline.cancelDictation()
        displayedText = ""
        activeAlternatives = []
        lastSyncedAlternatives = []
        activeSessionID = ""
        recordingStartedAt = nil
        lastRecordedHistoryID = nil
        lastOutcome = pipeline.lastOutcome
        publishBridgeState(force: true)
        syncLiveActivity(force: true)
        showToast("Dictation cancelled")
    }

    func reTidyCurrentTranscript(with preset: PromptPreset? = nil) async {
        let source = pipeline.rawTranscript
        guard !source.isEmpty else { return }
        let targetPreset = preset ?? selectedPreset
        let result = await pipeline.reTidy(rawText: source, preset: targetPreset, settings: settings)
        displayedText = result
        lastOutcome = pipeline.lastOutcome

        if !result.isEmpty,
           let first = history.first,
           (lastRecordedHistoryID == first.id || first.rawText == source) {
            history[0].finalText = result
            history[0].presetID = targetPreset.id
            history[0].tidyMs = pipeline.lastTidyMs
            bridge.writeHistory(history)
        }

        if settings.autoCopyInApp && !result.isEmpty {
            UIPasteboard.general.string = result
            showToast("Re-tidied & copied")
        }
        publishBridgeState(force: true)
    }

    func replaceWordAlternative(at tokenIndex: Int, with alternative: WordAlternative) {
        if activeAlternatives.isEmpty {
            activeAlternatives = pipeline.alternatives
        }
        guard tokenIndex < activeAlternatives.count else { return }
        var group = activeAlternatives[tokenIndex]
        guard let oldToken = group.first?.token, !oldToken.isEmpty else { return }
        let newToken = alternative.token
        guard !newToken.isEmpty else { return }

        let oldTrimmed = oldToken.trimmingCharacters(in: .whitespaces)
        let newTrimmed = newToken.trimmingCharacters(in: .whitespaces)
        let targetOccurrence = activeAlternatives[..<tokenIndex].filter {
            $0.first?.token.trimmingCharacters(in: .whitespaces) == oldTrimmed
        }.count

        let base = displayedText.isEmpty ? pipeline.finalText : displayedText
        guard !base.isEmpty else { return }

        let matchRange = Self.findOccurrenceRange(of: oldToken, in: base, occurrence: targetOccurrence)
            ?? Self.findOccurrenceRange(of: oldTrimmed, in: base, occurrence: targetOccurrence)

        guard let range = matchRange else {
            showToast("Word no longer matches current text")
            return
        }

        let replacement = (base[range] == oldToken[...]) ? newToken : newTrimmed
        displayedText = base.replacingCharacters(in: range, with: replacement)

        // Move selected option to index 0 so chips and subsequent swaps stay consistent.
        if let existingIndex = group.firstIndex(where: { $0.token == newToken }) {
            let chosen = group.remove(at: existingIndex)
            group.insert(chosen, at: 0)
        } else {
            group.insert(alternative, at: 0)
        }
        activeAlternatives[tokenIndex] = group

        if settings.autoCopyInApp {
            UIPasteboard.general.string = displayedText
        }
        if let first = history.first,
           (lastRecordedHistoryID == first.id || (!pipeline.rawTranscript.isEmpty && first.rawText == pipeline.rawTranscript)) {
            history[0].finalText = displayedText
            bridge.writeHistory(history)
        }
        publishBridgeState(force: true)
        showToast("Replaced with \"\(newTrimmed)\"")
    }

    private static func findOccurrenceRange(of needle: String, in haystack: String, occurrence: Int) -> Range<String.Index>? {
        guard !needle.isEmpty, occurrence >= 0 else { return nil }
        var searchStart = haystack.startIndex
        var foundCount = 0
        while searchStart < haystack.endIndex,
              let range = haystack.range(of: needle, range: searchStart..<haystack.endIndex) {
            if foundCount == occurrence {
                return range
            }
            foundCount += 1
            searchStart = range.upperBound
        }
        return nil
    }

    func copyText(_ text: String, label: String = "Copied") {
        guard !text.isEmpty else { return }
        UIPasteboard.general.string = text
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        showToast(label)
    }

    func saveDisplayedTextToHistory() {
        let final = displayedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !final.isEmpty else { return }
        let item = DictationHistoryItem(
            id: UUID(),
            createdAt: Date(),
            rawText: pipeline.rawTranscript.isEmpty ? final : pipeline.rawTranscript,
            finalText: final,
            language: pipeline.detectedLanguage,
            presetID: settings.selectedPresetID,
            asrMs: pipeline.lastASRMs,
            tidyMs: pipeline.lastTidyMs,
            durationSeconds: pipeline.durationSeconds
        )
        history.insert(item, at: 0)
        lastRecordedHistoryID = item.id
        if history.count > SharedConstants.maxHistoryItems {
            history = Array(history.prefix(SharedConstants.maxHistoryItems))
        }
        bridge.writeHistory(history)
        showToast("Saved to history")
    }

    func deleteHistory(at offsets: IndexSet) {
        history.remove(atOffsets: offsets)
        bridge.writeHistory(history)
    }

    func deleteHistoryItem(_ item: DictationHistoryItem) {
        history.removeAll { $0.id == item.id }
        if lastRecordedHistoryID == item.id {
            lastRecordedHistoryID = nil
        }
        bridge.writeHistory(history)
    }

    func clearHistory() {
        history.removeAll()
        lastRecordedHistoryID = nil
        bridge.writeHistory(history)
        showToast("History cleared")
    }

    func unloadModels() {
        pipeline.unloadModels()
        warmExpiresAt = nil
        warmRemainingSeconds = nil
        liveActivity.end(immediately: true)
        availableMemoryMB = MemoryMonitor.availableMemoryMB()
        publishBridgeState(force: true)
        showToast("Models unloaded from memory")
    }

    // MARK: - Diagnostics & Report

    func refreshDiagnostics() {
        appGroupStatus = bridge.refreshAppGroupStatus()
        availableMemoryMB = MemoryMonitor.availableMemoryMB()
        keyboardHeartbeat = bridge.readKeyboardHeartbeat()
        refreshStorageState()
        DiagnosticsLog.shared.info(
            "app",
            "Refreshed diagnostics · group=\(appGroupStatus.source.rawValue)(\(appGroupStatus.isAvailable ? "ok" : "unavailable")) · freeRAM=\(availableMemoryMB)MB · freeDisk=\(String(format: "%.2f", Double(availableDiskBytes) / 1e9))GB · kbSeen=\(keyboardHeartbeat != nil)"
        )
    }

    func buildDiagnosticsReport() -> String {
        let modelLines = ModelKind.allCases.map { kind -> String in
            let installed = installedModels.contains(kind)
            let bytes = installedBytes[kind] ?? 0
            return "  \(kind.rawValue): installed=\(installed) bytes=\(bytes) (\(String(format: "%.2f", Double(bytes) / 1e9)) GB)"
        }.joined(separator: "\n")

        let kbLine: String = {
            if let hb = keyboardHeartbeat {
                return "lastSeen=\(hb.lastSeenAt.ISO8601Format()) hasFullAccess=\(hb.hasFullAccess) lastCommitted=\(hb.lastCommittedSessionID ?? "none")"
            }
            return "no heartbeat recorded yet"
        }()

        let captureLine: String = {
            if let s = pipeline.lastCaptureStats {
                return String(
                    format: "samples=%d dur=%.2fs taps=%d rms=%.5f peak=%.5f maxWinRMS=%.5f routeChanges=%d(%@) convErrors=%d(%@) fmt=%@",
                    s.capturedSampleCount,
                    s.durationSeconds,
                    s.tapCallbackCount,
                    s.rms,
                    s.peak,
                    s.maxWindowRMS,
                    s.routeChangeCount,
                    s.lastRouteReason,
                    s.conversionErrorCount,
                    s.lastConversionError ?? "none",
                    s.inputFormatDescription
                )
            }
            return "none"
        }()

        let outcomeLine: String = {
            if let outcome = lastOutcome ?? pipeline.lastOutcome {
                return "\(outcome.kind.rawValue) | \(outcome.message) | detail=\(outcome.detail ?? "none")"
            }
            return "none"
        }()

        let header = """
        === Local Typeless Diagnostics Report ===
        App: \(Self.appVersionLabel())
        Device: \(Self.deviceModelIdentifier()) · iOS \(UIDevice.current.systemVersion)
        Generated: \(Date().ISO8601Format())
        App Group: \(appGroupStatus.resolvedGroupID ?? "unavailable") (available=\(appGroupStatus.isAvailable), source=\(appGroupStatus.source.rawValue))
        Memory Free: \(MemoryMonitor.availableMemoryMB()) MB
        Disk Free: \(String(format: "%.2f", Double(ModelDownloader.availableDiskBytes()) / 1e9)) GB
        Live Activities Supported: \(liveActivity.isSupported)
        Pipeline: phase=\(pipeline.phase.rawValue) warm=\(pipeline.isWarm) asrLoaded=\(pipeline.isASRLoaded) tidyLoaded=\(pipeline.isTidyLoaded) asrOnly=\(settings.asrOnlyMode) autoTidy=\(settings.autoTidyEnabled) preset=\(settings.selectedPresetID)
        Models:
        \(modelLines)
        Keyboard: \(kbLine)
        Last Capture: \(captureLine)
        Last Outcome: \(outcomeLine)
        """

        return DiagnosticsLog.shared.formattedReport(header: header)
    }

    func copyDiagnosticsReport() {
        refreshDiagnostics()
        copyText(buildDiagnosticsReport(), label: "Diagnostics report copied")
    }

    // MARK: - Model Store Management

    func refreshStorageState() {
        availableDiskBytes = ModelDownloader.availableDiskBytes()
        var installed = Set<ModelKind>()
        var bytesMap: [ModelKind: Int64] = [:]
        for kind in ModelKind.allCases {
            if downloader.isInstalled(kind) {
                installed.insert(kind)
            }
            bytesMap[kind] = downloader.installedBytes(kind)
        }
        installedModels = installed
        installedBytes = bytesMap
        appGroupStatus = bridge.appGroupStatus
    }

    func startDownload(_ kind: ModelKind) {
        guard downloadTasks[kind] == nil else { return }
        let baseURL = settings.hfMirrorBaseURL
        let spec = ModelManifest.spec(for: kind)
        let token = UUID()
        downloadTaskIDs[kind] = token
        pausedDownloads.remove(kind)

        let existingBytes = downloader.installedBytes(kind)
        let priorCompletedFiles = downloadProgress[kind]?.completedFiles ?? 0
        downloadProgress[kind] = DownloadProgress(
            kind: kind,
            fileName: "Connecting…",
            completedFiles: priorCompletedFiles,
            totalFiles: spec.files.count,
            completedBytes: existingBytes,
            totalBytes: spec.totalBytes,
            bytesPerSecond: 0,
            isVerifying: false,
            isComplete: false,
            errorMessage: nil
        )

        DiagnosticsLog.shared.info("models", "Starting download \(kind.rawValue) from \(baseURL)")

        downloadTasks[kind] = Task { [weak self] in
            guard let self else { return }
            defer {
                if self.downloadTaskIDs[kind] == token {
                    self.downloadTasks[kind] = nil
                    self.downloadTaskIDs[kind] = nil
                }
                self.refreshStorageState()
            }

            do {
                try await self.downloader.download(kind, baseURL: baseURL) { [weak self] progress in
                    Task { @MainActor [weak self] in
                        guard let self, self.downloadTaskIDs[kind] == token else { return }
                        self.downloadProgress[kind] = progress
                    }
                }
                if self.downloadTaskIDs[kind] == token {
                    self.pausedDownloads.remove(kind)
                    self.downloadProgress[kind] = nil
                    DiagnosticsLog.shared.info("models", "Completed download \(kind.rawValue)")
                    self.showToast("\(kind == .asr ? "Qwen3-ASR" : "Qwen3.5-0.8B") ready")
                }
            } catch is CancellationError {
                if self.downloadTaskIDs[kind] == token {
                    self.markDownloadPaused(kind)
                    self.showToast("Download paused")
                }
            } catch ModelDownloaderError.cancelled {
                if self.downloadTaskIDs[kind] == token {
                    self.markDownloadPaused(kind)
                    self.showToast("Download paused")
                }
            } catch {
                guard self.downloadTaskIDs[kind] == token else { return }
                self.pausedDownloads.remove(kind)
                DiagnosticsLog.shared.error("models", "Download failed (\(kind.rawValue)): \(error.localizedDescription)")
                self.downloadProgress[kind] = DownloadProgress(
                    kind: kind,
                    fileName: "",
                    completedFiles: self.downloadProgress[kind]?.completedFiles ?? 0,
                    totalFiles: spec.files.count,
                    completedBytes: max(self.downloadProgress[kind]?.completedBytes ?? 0, self.downloader.installedBytes(kind)),
                    totalBytes: spec.totalBytes,
                    bytesPerSecond: 0,
                    isVerifying: false,
                    isComplete: false,
                    errorMessage: error.localizedDescription
                )
            }
        }
    }

    func pauseDownload(_ kind: ModelKind) {
        downloadTasks[kind]?.cancel()
        downloadTasks[kind] = nil
        downloadTaskIDs[kind] = nil
        downloader.cancel(kind)
        markDownloadPaused(kind)
        showToast("Download paused")
    }

    private func markDownloadPaused(_ kind: ModelKind) {
        pausedDownloads.insert(kind)
        let spec = ModelManifest.spec(for: kind)
        let existing = downloadProgress[kind]
        downloadProgress[kind] = DownloadProgress(
            kind: kind,
            fileName: existing?.fileName ?? "",
            completedFiles: existing?.completedFiles ?? 0,
            totalFiles: existing?.totalFiles ?? spec.files.count,
            completedBytes: max(existing?.completedBytes ?? 0, downloader.installedBytes(kind)),
            totalBytes: existing?.totalBytes ?? spec.totalBytes,
            bytesPerSecond: 0,
            isVerifying: false,
            isComplete: false,
            errorMessage: nil
        )
    }

    func isDownloading(_ kind: ModelKind) -> Bool {
        downloadTasks[kind] != nil
    }

    func isDownloadPaused(_ kind: ModelKind) -> Bool {
        pausedDownloads.contains(kind) && downloadTasks[kind] == nil && !installedModels.contains(kind)
    }

    func deleteModel(_ kind: ModelKind) {
        downloadTasks[kind]?.cancel()
        downloadTasks[kind] = nil
        downloadTaskIDs[kind] = nil
        downloader.cancel(kind)
        pausedDownloads.remove(kind)
        pipeline.unloadModels()
        do {
            try downloader.deleteModel(kind)
            downloadProgress[kind] = nil
            refreshStorageState()
            showToast("Deleted \(kind == .asr ? "Qwen3-ASR" : "Qwen3.5-0.8B")")
        } catch {
            showToast("Delete failed: \(error.localizedDescription)")
        }
    }

    func clearCoreAICache() {
        do {
            try ModelDownloader.clearCoreAICache()
            cacheStatusMessage = "Core AI cache cleared. Next launch will recompile models cleanly."
            DiagnosticsLog.shared.info("models", "Core AI cache cleared by user")
            showToast("Core AI cache cleared")
        } catch {
            cacheStatusMessage = "Failed to clear cache: \(error.localizedDescription)"
            DiagnosticsLog.shared.error("models", "Failed clearing Core AI cache: \(error.localizedDescription)")
        }
    }

    // MARK: - Darwin Commands & State Publishing

    private static let pendingCommandMaxAgeSeconds: TimeInterval = 15.0

    private func observeCommands() {
        commandObserver = bridge.observeCommands { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, let command = self.bridge.readCommand() else { return }
                self.handleCommand(command)
            }
        }

        // In-process fallback for AppIntents when App Group is unavailable or Darwin notify is skipped.
        NotificationCenter.default.publisher(for: .localTypelessIntentCommand)
            .receive(on: RunLoop.main)
            .sink { [weak self] notification in
                guard let self, let command = notification.object as? DictationCommand else { return }
                self.handleCommand(command)
            }
            .store(in: &cancellables)
    }

    private func drainPendingCommandIfFresh() {
        guard let command = bridge.readCommand() else { return }
        let age = Date().timeIntervalSince(command.timestamp)
        bridge.clearCommand()
        guard age >= -5.0 && age <= Self.pendingCommandMaxAgeSeconds else { return }
        Task { @MainActor [weak self] in
            self?.handleCommand(command)
        }
    }

    private func handleCommand(_ command: DictationCommand) {
        guard command.id != lastHandledCommandID else { return }
        lastHandledCommandID = command.id
        bridge.clearCommand()

        DiagnosticsLog.shared.debug("ipc", "Received command \(command.action.rawValue) id=\(command.id.prefix(8))")

        switch command.action {
        case .start:
            guard !pipeline.phase.isActive else { return }
            Task { await startDictation() }
        case .stop:
            Task { await stopDictation() }
        case .toggle:
            toggleDictation()
        case .cancel:
            cancelDictation()
        case .setPreset:
            if let presetID = command.presetID,
               let preset = allPresets.first(where: { $0.id == presetID }) {
                selectPreset(preset, reTidyIfAvailable: false)
            }
        case .ping:
            publishBridgeState(force: true)
        }
    }

    private func startHeartbeatTimer() {
        heartbeatTimer?.invalidate()
        heartbeatTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.handleHeartbeatTick()
            }
        }
    }

    private func handleHeartbeatTick() {
        if pipeline.isWarm {
            if let expires = warmExpiresAt {
                let remaining = max(0, Int(expires.timeIntervalSinceNow.rounded(.down)))
                warmRemainingSeconds = remaining
                if remaining == 0 && pipeline.phase == .idle {
                    pipeline.stopWarmSession()
                    warmExpiresAt = nil
                    warmRemainingSeconds = nil
                    liveActivity.end(immediately: true)
                }
            }
            publishBridgeState(force: true)
            if pipeline.phase == .listening {
                syncLiveActivity(force: false)
            }
        } else {
            warmRemainingSeconds = nil
        }
    }

    private func resetWarmDeadline() {
        let minutes = max(1, settings.warmSessionIdleMinutes)
        warmExpiresAt = Date().addingTimeInterval(TimeInterval(minutes * 60))
        warmRemainingSeconds = minutes * 60
    }

    private func publishBridgeState(force: Bool) {
        let now = Date()
        if !force && now.timeIntervalSince(lastPublishedStateAt) < Self.stateThrottleInterval {
            return
        }
        lastPublishedStateAt = now

        let alternativesToSend: [[WordAlternative]]? = (pipeline.phase == .listening || activeAlternatives.isEmpty)
            ? nil
            : activeAlternatives

        let state = DictationState(
            phase: pipeline.phase,
            sessionID: activeSessionID,
            isWarm: pipeline.isWarm,
            audioLevel: pipeline.audioLevel,
            rawTranscript: pipeline.rawTranscript,
            tidiedTranscript: pipeline.tidiedTranscript,
            finalText: displayedText.isEmpty ? pipeline.finalText : displayedText,
            detectedLanguage: pipeline.detectedLanguage,
            latencyASRMs: pipeline.lastASRMs,
            latencyTidyMs: pipeline.lastTidyMs,
            durationSeconds: elapsedRecordingSeconds,
            errorMessage: pipeline.errorMessage,
            selectedPresetID: settings.selectedPresetID,
            alternatives: alternativesToSend,
            updatedAt: now,
            memoryAvailableMB: availableMemoryMB > 0 ? availableMemoryMB : pipeline.memoryAvailableMB,
            asrOnlyMode: settings.asrOnlyMode,
            lastOutcome: lastOutcome ?? pipeline.lastOutcome,
            keyboardLastSeenAt: keyboardHeartbeat?.lastSeenAt
        )
        bridge.writeState(state)
    }

    private func syncLiveActivity(force: Bool = false) {
        let shouldShow = pipeline.isWarm
            || pipeline.phase == .warmingUp
            || pipeline.phase == .listening
            || pipeline.phase == .transcribing
            || pipeline.phase == .tidying
            || pipeline.phase == .error

        guard shouldShow else {
            liveActivity.end()
            return
        }

        let now = Date()
        if !force && now.timeIntervalSince(lastLiveActivityUpdateAt) < Self.liveActivityThrottleInterval {
            return
        }
        lastLiveActivityUpdateAt = now

        let preview: String = {
            if !displayedText.isEmpty { return displayedText }
            if !pipeline.rawTranscript.isEmpty { return pipeline.rawTranscript }
            return pipeline.compileStatusMessage ?? ""
        }()

        liveActivity.startOrUpdate(
            sessionID: activeSessionID,
            phase: pipeline.phase,
            isWarm: pipeline.isWarm,
            audioLevel: pipeline.audioLevel,
            previewText: preview,
            presetName: selectedPreset.name,
            elapsedSeconds: max(0, Int(elapsedRecordingSeconds.rounded(.down))),
            errorMessage: pipeline.errorMessage
        )
    }

    func showToast(_ message: String) {
        guard !message.isEmpty else { return }
        toastMessage = message
        toastClearTask?.cancel()
        toastClearTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2.2))
            if !Task.isCancelled {
                self?.toastMessage = nil
            }
        }
    }

    private static func appVersionLabel() -> String {
        let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "?"
        let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "?"
        return "\(version) (\(build))"
    }

    private static func deviceModelIdentifier() -> String {
        var systemInfo = utsname()
        uname(&systemInfo)
        return withUnsafePointer(to: &systemInfo.machine) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: 1) { cStr in
                String(cString: cStr)
            }
        }
    }
}
