import Combine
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

    // MARK: - Subsystems

    let bridge = DictationBridge()
    let pipeline = VoicePipeline()
    let downloader = ModelDownloader()
    private let liveActivity = LiveActivityManager.shared

    // MARK: - Published App State

    @Published var selectedTab: Tab = .dictate
    @Published var settings: SharedSettings
    @Published var history: [DictationHistoryItem] = []

    @Published var activeSessionID: String = ""
    @Published var showRawComparison: Bool
    @Published var displayedText: String = ""
    @Published var toastMessage: String?
    @Published var isShowingOnboarding: Bool

    // Model installation & download states
    @Published var installedModels: Set<ModelKind> = []
    @Published var installedBytes: [ModelKind: Int64] = [:]
    @Published var downloadProgress: [ModelKind: DownloadProgress] = [:]
    @Published var availableDiskBytes: Int64 = 0
    @Published var cacheStatusMessage: String?

    // Warm session countdown & diagnostics
    @Published var warmRemainingSeconds: Int?
    @Published var appGroupStatus: AppGroupStatus

    private var cancellables = Set<AnyCancellable>()
    private var commandObserver: DarwinNotificationToken?
    private var downloadTasks: [ModelKind: Task<Void, Never>] = [:]
    private var downloadTaskIDs: [ModelKind: UUID] = [:]
    private var heartbeatTimer: Timer?
    private var toastClearTask: Task<Void, Never>?
    private var warmExpiresAt: Date?
    private var recordingStartedAt: Date?
    private var lastHandledCommandID: String?
    private var lastPublishedStateAt: Date = .distantPast

    private static let onboardingKey = "localtypeless.onboarding.completed"

    // MARK: - Init

    init() {
        let initialSettings = bridge.readSettings() ?? SharedSettings()
        self.settings = initialSettings
        self.showRawComparison = initialSettings.showRawComparison
        self.history = bridge.readHistory()
        self.appGroupStatus = bridge.appGroupStatus
        self.isShowingOnboarding = !UserDefaults.standard.bool(forKey: Self.onboardingKey)

        refreshStorageState()
        bindPipeline()
        observeCommands()
        drainPendingCommandIfFresh()
        startHeartbeatTimer()
        publishBridgeState(force: true)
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

        pipeline.objectWillChange
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in
                guard let self else { return }
                self.objectWillChange.send()
                self.syncDisplayedText()
                self.publishBridgeState(force: false)
                self.syncLiveActivity()
            }
            .store(in: &cancellables)
    }

    private func syncDisplayedText() {
        if !pipeline.finalText.isEmpty {
            displayedText = pipeline.finalText
        } else if !pipeline.tidiedTranscript.isEmpty {
            displayedText = pipeline.tidiedTranscript
        } else if !pipeline.rawTranscript.isEmpty {
            displayedText = pipeline.rawTranscript
        }
    }

    // MARK: - Onboarding

    func completeOnboarding() {
        UserDefaults.standard.set(true, forKey: Self.onboardingKey)
        isShowingOnboarding = false
    }

    // MARK: - URL Scheme Handling

    func handleOpenURL(_ url: URL) {
        guard url.scheme?.lowercased() == SharedConstants.urlScheme else { return }
        switch url.host?.lowercased() {
        case "dictate":
            selectedTab = .dictate
            Task {
                if pipeline.phase != .listening {
                    await startDictation()
                }
            }
        case "stop":
            selectedTab = .dictate
            Task {
                if pipeline.phase == .listening {
                    await stopDictation()
                }
            }
        case "settings":
            selectedTab = .settings
        case "models":
            selectedTab = .models
        default:
            break
        }
    }

    // MARK: - Settings & Presets

    func updateSettings(_ mutate: (inout SharedSettings) -> Void) {
        mutate(&settings)
        showRawComparison = settings.showRawComparison
        bridge.writeSettings(settings)
        publishBridgeState(force: true)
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
        var cleanPrefix = prefixText
        if !cleanPrefix.isEmpty && !cleanPrefix.hasSuffix("\n") {
            cleanPrefix.append("\n")
        }
        let preset = PromptPreset(
            id: "custom_\(UUID().uuidString.prefix(8))",
            name: name.trimmingCharacters(in: .whitespacesAndNewlines),
            localizedSubtitle: subtitle.trimmingCharacters(in: .whitespacesAndNewlines),
            prefixText: cleanPrefix,
            isBuiltIn: false,
            enabled: true
        )
        updateSettings { $0.customPrompts.append(preset) }
        showToast("Saved preset \"\(preset.name)\"")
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
                resetWarmDeadline()
                showToast("ANE warm — keyboard won't switch apps")
            }
            publishBridgeState(force: true)
            syncLiveActivity()
        }
    }

    func startDictation() async {
        refreshStorageState()
        guard isASRInstalled else {
            selectedTab = .models
            showToast("Download Qwen3-ASR in Models tab first")
            return
        }

        activeSessionID = UUID().uuidString
        recordingStartedAt = Date()
        displayedText = ""
        resetWarmDeadline()

        await pipeline.startDictation(settings: settings)
        publishBridgeState(force: true)
        syncLiveActivity()
    }

    func stopDictation() async {
        let item = await pipeline.stopDictation(settings: settings)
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
            }
            publishBridgeState(force: true)
            syncLiveActivity()
        }
    }

    private func recordCompletedItem(_ item: DictationHistoryItem) {
        recordingStartedAt = nil
        resetWarmDeadline()

        if history.first?.id != item.id {
            history.insert(item, at: 0)
            if history.count > SharedConstants.maxHistoryItems {
                history = Array(history.prefix(SharedConstants.maxHistoryItems))
            }
            bridge.writeHistory(history)
        }

        displayedText = item.finalText
        if settings.autoCopyInApp && !item.finalText.isEmpty {
            UIPasteboard.general.string = item.finalText
            showToast("Copied to clipboard")
        }

        publishBridgeState(force: true)
        syncLiveActivity()
    }

    func cancelDictation() {
        pipeline.cancelDictation()
        recordingStartedAt = nil
        publishBridgeState(force: true)
        syncLiveActivity()
        showToast("Dictation cancelled")
    }

    func reTidyCurrentTranscript(with preset: PromptPreset? = nil) async {
        let source = pipeline.rawTranscript
        guard !source.isEmpty else { return }
        let targetPreset = preset ?? selectedPreset
        let result = await pipeline.reTidy(rawText: source, preset: targetPreset, settings: settings)
        displayedText = result
        if settings.autoCopyInApp && !result.isEmpty {
            UIPasteboard.general.string = result
            showToast("Re-tidied & copied")
        }
        publishBridgeState(force: true)
    }

    func replaceWordAlternative(at tokenIndex: Int, with alternative: WordAlternative) {
        let alts = pipeline.alternatives
        guard tokenIndex < alts.count else { return }
        let oldToken = alts[tokenIndex].first?.token ?? ""
        let trimmedNew = alternative.token
        guard !trimmedNew.isEmpty else { return }

        if !oldToken.isEmpty {
            let base = displayedText.isEmpty ? pipeline.finalText : displayedText
            if let range = base.range(of: oldToken) {
                displayedText = base.replacingCharacters(in: range, with: trimmedNew)
            } else {
                displayedText = base + " " + trimmedNew
            }
            if settings.autoCopyInApp {
                UIPasteboard.general.string = displayedText
            }
            showToast("Replaced with \"\(trimmedNew.trimmingCharacters(in: .whitespaces))\"")
        }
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
        bridge.writeHistory(history)
    }

    func clearHistory() {
        history.removeAll()
        bridge.writeHistory(history)
        showToast("History cleared")
    }

    func unloadModels() {
        pipeline.unloadModels()
        warmExpiresAt = nil
        warmRemainingSeconds = nil
        liveActivity.end(immediately: true)
        publishBridgeState(force: true)
        showToast("Models unloaded from memory")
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
        let token = UUID()
        downloadTaskIDs[kind] = token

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
                try await self.downloader.download(kind, baseURL: baseURL) { progress in
                    Task { @MainActor [weak self] in
                        guard let self, self.downloadTaskIDs[kind] == token else { return }
                        self.downloadProgress[kind] = progress
                    }
                }
                if self.downloadTaskIDs[kind] == token {
                    self.showToast("\(kind == .asr ? "Qwen3-ASR" : "Qwen3.5-0.8B") ready")
                }
            } catch is CancellationError {
                if self.downloadTaskIDs[kind] == token {
                    self.downloadProgress[kind] = nil
                    self.showToast("Download paused")
                }
            } catch ModelDownloaderError.cancelled {
                if self.downloadTaskIDs[kind] == token {
                    self.downloadProgress[kind] = nil
                    self.showToast("Download paused")
                }
            } catch {
                guard self.downloadTaskIDs[kind] == token else { return }
                let spec = ModelManifest.spec(for: kind)
                self.downloadProgress[kind] = DownloadProgress(
                    kind: kind,
                    fileName: "",
                    completedFiles: 0,
                    totalFiles: spec.files.count,
                    completedBytes: self.downloader.installedBytes(kind),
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
        downloader.cancel(kind)
        downloadTasks[kind]?.cancel()
        downloadTasks[kind] = nil
        downloadTaskIDs[kind] = nil
    }

    func isDownloading(_ kind: ModelKind) -> Bool {
        downloadTasks[kind] != nil
    }

    func deleteModel(_ kind: ModelKind) {
        pauseDownload(kind)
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
            showToast("Core AI cache cleared")
        } catch {
            cacheStatusMessage = "Failed to clear cache: \(error.localizedDescription)"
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

        switch command.action {
        case .start:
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
                syncLiveActivity()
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
        if !force && now.timeIntervalSince(lastPublishedStateAt) < 0.12 {
            return
        }
        lastPublishedStateAt = now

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
            alternatives: pipeline.alternatives.isEmpty ? nil : pipeline.alternatives,
            updatedAt: now,
            memoryAvailableMB: pipeline.memoryAvailableMB,
            asrOnlyMode: settings.asrOnlyMode
        )
        bridge.writeState(state)
    }

    private func syncLiveActivity() {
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

    private func showToast(_ message: String) {
        toastMessage = message
        toastClearTask?.cancel()
        toastClearTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2.2))
            if !Task.isCancelled {
                self?.toastMessage = nil
            }
        }
    }
}
