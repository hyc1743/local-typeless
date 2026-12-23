import LocalTypelessIPC
import UIKit

/// Pure UIKit custom keyboard extension designed for minimal memory footprint (<10 MB).
/// Zero ML frameworks are imported here: audio capture & ANE inference execute in the
/// companion host app via App Group IPC + Darwin notifications.
final class KeyboardViewController: UIInputViewController {
    // MARK: - Palette (adaptive dark/light, calm Typeless aesthetic)

    private enum Palette {
        static let surface = UIColor { t in
            t.userInterfaceStyle == .dark
                ? UIColor(red: 0.08, green: 0.09, blue: 0.12, alpha: 1.0)
                : UIColor(red: 0.93, green: 0.94, blue: 0.96, alpha: 1.0)
        }
        static let card = UIColor { t in
            t.userInterfaceStyle == .dark
                ? UIColor(red: 0.13, green: 0.15, blue: 0.20, alpha: 1.0)
                : UIColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0)
        }
        static let key = UIColor { t in
            t.userInterfaceStyle == .dark
                ? UIColor(red: 0.19, green: 0.21, blue: 0.27, alpha: 1.0)
                : UIColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0)
        }
        static let keySecondary = UIColor { t in
            t.userInterfaceStyle == .dark
                ? UIColor(red: 0.14, green: 0.16, blue: 0.21, alpha: 1.0)
                : UIColor(red: 0.85, green: 0.87, blue: 0.91, alpha: 1.0)
        }
        static let primaryText = UIColor { t in
            t.userInterfaceStyle == .dark
                ? UIColor(white: 0.96, alpha: 1.0)
                : UIColor(red: 0.09, green: 0.11, blue: 0.16, alpha: 1.0)
        }
        static let secondaryText = UIColor { t in
            t.userInterfaceStyle == .dark
                ? UIColor(white: 0.66, alpha: 1.0)
                : UIColor(red: 0.37, green: 0.41, blue: 0.49, alpha: 1.0)
        }
        static let indigo = UIColor(red: 0.36, green: 0.51, blue: 0.98, alpha: 1.0)
        static let emerald = UIColor(red: 0.18, green: 0.80, blue: 0.55, alpha: 1.0)
        static let amber = UIColor(red: 0.96, green: 0.65, blue: 0.19, alpha: 1.0)
        static let coral = UIColor(red: 0.98, green: 0.34, blue: 0.38, alpha: 1.0)
        static let violet = UIColor(red: 0.62, green: 0.46, blue: 0.98, alpha: 1.0)
        static let border = UIColor { t in
            t.userInterfaceStyle == .dark
                ? UIColor(white: 1.0, alpha: 0.08)
                : UIColor(white: 0.0, alpha: 0.08)
        }
    }

    // MARK: - State & IPC

    private let bridge = DictationBridge()
    private var stateObserver: DarwinNotificationToken?
    private var refreshTimer: Timer?
    private var pulseTimer: Timer?
    private var deleteRepeatTimer: Timer?

    private var latestState = DictationState()
    private var latestSettings = SharedSettings()
    private var availablePresets: [PromptPreset] = PromptPreset.builtIn

    private var activeInsertionSessionID: String?
    private var activeInsertedText: String = ""
    private var lastCommittedSessionID: String?
    private var lastInsertedLengthForUndo: Int = 0
    private var openFailureMessage: String?
    private var pulseToggle: Bool = false

    private static let warmStaleThresholdSeconds: TimeInterval = 5.0
    private static let readyAutoInsertMaxAgeSeconds: TimeInterval = 20.0

    // MARK: - Views

    private let rootStack = UIStackView()
    private let bannerContainer = UIView()
    private let bannerLabel = UILabel()

    private let statusDot = UIView()
    private let statusLabel = UILabel()
    private let presetButton = UIButton(type: .system)
    private let pasteButton = UIButton(type: .system)
    private let undoButton = UIButton(type: .system)

    private let previewCard = UIView()
    private let previewLabel = UILabel()

    private let voiceButton = UIControl()
    private let voiceIconView = UIImageView()
    private let voiceTitleLabel = UILabel()
    private let voiceSubtitleLabel = UILabel()
    private let waveformStack = UIStackView()
    private var waveformBars: [UIView] = []
    private var waveformHeightConstraints: [NSLayoutConstraint] = []

    private let globeButton = UIButton(type: .system)
    private let spaceButton = UIButton(type: .system)
    private let returnButton = UIButton(type: .system)
    private let deleteButton = UIButton(type: .system)

    private var heightConstraint: NSLayoutConstraint?

    // MARK: - Lifecycle

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = Palette.surface
        lastCommittedSessionID = bridge.readLastCommittedSessionID()
        buildInterface()
        reloadFromBridge(allowInsertion: false, isInitialAppear: true)
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        openFailureMessage = nil
        _ = bridge.refreshAppGroupStatus()
        lastCommittedSessionID = bridge.readLastCommittedSessionID() ?? lastCommittedSessionID
        updatePreferredHeight()
        updateReturnKeyTitle()
        globeButton.isHidden = !needsInputModeSwitchKey
        publishKeyboardHeartbeat()
        reloadFromBridge(allowInsertion: true, isInitialAppear: true)
        startObserving()
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        stopObserving()
        stopDeleteRepeat()
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        updateReturnKeyTitle()
        // If the user switches fields or moves focus externally, reset incremental replacement anchor.
        if latestState.phase != .listening && latestState.phase != .transcribing && latestState.phase != .tidying {
            activeInsertionSessionID = nil
            activeInsertedText = ""
        }
    }

    // MARK: - UI Construction

    private func buildInterface() {
        rootStack.axis = .vertical
        rootStack.spacing = 8
        rootStack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(rootStack)

        NSLayoutConstraint.activate([
            rootStack.topAnchor.constraint(equalTo: view.topAnchor, constant: 8),
            rootStack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 8),
            rootStack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -8),
            rootStack.bottomAnchor.constraint(lessThanOrEqualTo: view.bottomAnchor, constant: -8)
        ])

        buildBanner()
        buildStatusStrip()
        buildPreviewStrip()
        buildVoiceBar()
        buildUtilityRow()
    }

    private func updatePreferredHeight() {
        let targetHeight: CGFloat = bannerContainer.isHidden ? 202 : 238
        if let hc = heightConstraint {
            hc.constant = targetHeight
        } else {
            let hc = view.heightAnchor.constraint(equalToConstant: targetHeight)
            hc.priority = .init(999)
            hc.isActive = true
            heightConstraint = hc
        }
    }

    private func buildBanner() {
        bannerContainer.backgroundColor = Palette.amber.withAlphaComponent(0.16)
        bannerContainer.layer.cornerRadius = 10
        bannerContainer.layer.borderWidth = 1
        bannerContainer.layer.borderColor = Palette.amber.withAlphaComponent(0.35).cgColor
        bannerContainer.isHidden = true

        bannerLabel.font = .systemFont(ofSize: 11, weight: .medium)
        bannerLabel.textColor = Palette.primaryText
        bannerLabel.numberOfLines = 2
        bannerLabel.translatesAutoresizingMaskIntoConstraints = false
        bannerContainer.addSubview(bannerLabel)

        NSLayoutConstraint.activate([
            bannerLabel.topAnchor.constraint(equalTo: bannerContainer.topAnchor, constant: 6),
            bannerLabel.bottomAnchor.constraint(equalTo: bannerContainer.bottomAnchor, constant: -6),
            bannerLabel.leadingAnchor.constraint(equalTo: bannerContainer.leadingAnchor, constant: 10),
            bannerLabel.trailingAnchor.constraint(equalTo: bannerContainer.trailingAnchor, constant: -10)
        ])
        rootStack.addArrangedSubview(bannerContainer)
    }

    private func buildStatusStrip() {
        let row = UIStackView()
        row.axis = .horizontal
        row.alignment = .center
        row.spacing = 6

        statusDot.layer.cornerRadius = 4
        statusDot.backgroundColor = Palette.amber
        statusDot.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            statusDot.widthAnchor.constraint(equalToConstant: 8),
            statusDot.heightAnchor.constraint(equalToConstant: 8)
        ])

        statusLabel.font = .systemFont(ofSize: 12, weight: .semibold)
        statusLabel.textColor = Palette.secondaryText
        statusLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        configurePillButton(presetButton, title: "EN", systemImage: "sparkles")
        presetButton.addTarget(self, action: #selector(handleCyclePreset), for: .touchUpInside)

        configurePillButton(pasteButton, title: "Paste", systemImage: "doc.on.clipboard")
        pasteButton.addTarget(self, action: #selector(handlePasteLast), for: .touchUpInside)

        configurePillButton(undoButton, title: "Undo", systemImage: "arrow.uturn.backward")
        undoButton.addTarget(self, action: #selector(handleUndoInsert), for: .touchUpInside)
        undoButton.isEnabled = false
        undoButton.alpha = 0.45

        let spacer = UIView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)

        row.addArrangedSubview(statusDot)
        row.addArrangedSubview(statusLabel)
        row.addArrangedSubview(spacer)
        row.addArrangedSubview(presetButton)
        row.addArrangedSubview(pasteButton)
        row.addArrangedSubview(undoButton)
        row.heightAnchor.constraint(equalToConstant: 28).isActive = true

        rootStack.addArrangedSubview(row)
    }

    private func configurePillButton(_ button: UIButton, title: String, systemImage: String) {
        var config = UIButton.Configuration.filled()
        config.title = title
        config.image = UIImage(systemName: systemImage, withConfiguration: UIImage.SymbolConfiguration(pointSize: 10, weight: .semibold))
        config.imagePadding = 3
        config.baseBackgroundColor = Palette.card
        config.baseForegroundColor = Palette.primaryText
        config.cornerStyle = .capsule
        config.contentInsets = NSDirectionalEdgeInsets(top: 4, leading: 9, bottom: 4, trailing: 9)
        config.titleTextAttributesTransformer = UIConfigurationTextAttributesTransformer { incoming in
            var outgoing = incoming
            outgoing.font = UIFont.systemFont(ofSize: 11, weight: .semibold)
            return outgoing
        }
        button.configuration = config
        button.layer.borderWidth = 0.5
        button.layer.borderColor = Palette.border.cgColor
        button.layer.cornerRadius = 14
        button.clipsToBounds = true
    }

    private func buildPreviewStrip() {
        previewCard.backgroundColor = Palette.card
        previewCard.layer.cornerRadius = 12
        previewCard.layer.borderWidth = 0.5
        previewCard.layer.borderColor = Palette.border.cgColor
        previewCard.heightAnchor.constraint(equalToConstant: 44).isActive = true

        previewLabel.font = .systemFont(ofSize: 13, weight: .regular)
        previewLabel.textColor = Palette.secondaryText
        previewLabel.numberOfLines = 2
        previewLabel.lineBreakMode = .byTruncatingHead
        previewLabel.text = "Tap the voice bar to dictate"
        previewLabel.translatesAutoresizingMaskIntoConstraints = false
        previewCard.addSubview(previewLabel)

        NSLayoutConstraint.activate([
            previewLabel.centerYAnchor.constraint(equalTo: previewCard.centerYAnchor),
            previewLabel.leadingAnchor.constraint(equalTo: previewCard.leadingAnchor, constant: 12),
            previewLabel.trailingAnchor.constraint(equalTo: previewCard.trailingAnchor, constant: -12)
        ])

        rootStack.addArrangedSubview(previewCard)
    }

    private func buildVoiceBar() {
        voiceButton.backgroundColor = Palette.indigo
        voiceButton.layer.cornerRadius = 22
        voiceButton.layer.shadowColor = UIColor.black.cgColor
        voiceButton.layer.shadowOpacity = 0.14
        voiceButton.layer.shadowRadius = 8
        voiceButton.layer.shadowOffset = CGSize(width: 0, height: 3)
        voiceButton.heightAnchor.constraint(equalToConstant: 56).isActive = true
        voiceButton.addTarget(self, action: #selector(handleVoiceBarTap), for: .touchUpInside)
        voiceButton.addTarget(self, action: #selector(handleVoiceBarDown), for: .touchDown)
        voiceButton.addTarget(self, action: #selector(handleVoiceBarUp), for: [.touchUpInside, .touchUpOutside, .touchCancel])

        voiceIconView.image = UIImage(systemName: "mic.fill")
        voiceIconView.tintColor = .white
        voiceIconView.contentMode = .scaleAspectFit
        voiceIconView.translatesAutoresizingMaskIntoConstraints = false

        voiceTitleLabel.font = .systemFont(ofSize: 16, weight: .semibold)
        voiceTitleLabel.textColor = .white
        voiceTitleLabel.text = "Open & Dictate"

        voiceSubtitleLabel.font = .systemFont(ofSize: 11, weight: .medium)
        voiceSubtitleLabel.textColor = UIColor.white.withAlphaComponent(0.78)
        voiceSubtitleLabel.text = "Tap once to warm Neural Engine"

        let textStack = UIStackView(arrangedSubviews: [voiceTitleLabel, voiceSubtitleLabel])
        textStack.axis = .vertical
        textStack.spacing = 1
        textStack.isUserInteractionEnabled = false

        waveformStack.axis = .horizontal
        waveformStack.alignment = .center
        waveformStack.spacing = 4
        waveformStack.isUserInteractionEnabled = false
        for _ in 0..<5 {
            let bar = UIView()
            bar.backgroundColor = UIColor.white.withAlphaComponent(0.92)
            bar.layer.cornerRadius = 2
            bar.translatesAutoresizingMaskIntoConstraints = false
            let hc = bar.heightAnchor.constraint(equalToConstant: 6)
            NSLayoutConstraint.activate([
                bar.widthAnchor.constraint(equalToConstant: 4),
                hc
            ])
            waveformBars.append(bar)
            waveformHeightConstraints.append(hc)
            waveformStack.addArrangedSubview(bar)
        }

        let contentStack = UIStackView(arrangedSubviews: [voiceIconView, textStack, UIView(), waveformStack])
        contentStack.axis = .horizontal
        contentStack.alignment = .center
        contentStack.spacing = 12
        contentStack.isUserInteractionEnabled = false
        contentStack.translatesAutoresizingMaskIntoConstraints = false
        voiceButton.addSubview(contentStack)

        NSLayoutConstraint.activate([
            voiceIconView.widthAnchor.constraint(equalToConstant: 24),
            voiceIconView.heightAnchor.constraint(equalToConstant: 24),
            contentStack.leadingAnchor.constraint(equalTo: voiceButton.leadingAnchor, constant: 18),
            contentStack.trailingAnchor.constraint(equalTo: voiceButton.trailingAnchor, constant: -18),
            contentStack.centerYAnchor.constraint(equalTo: voiceButton.centerYAnchor)
        ])

        rootStack.addArrangedSubview(voiceButton)
    }

    private func buildUtilityRow() {
        let row = UIStackView()
        row.axis = .horizontal
        row.spacing = 6
        row.distribution = .fill
        row.heightAnchor.constraint(equalToConstant: 40).isActive = true

        styleKey(globeButton, background: Palette.keySecondary)
        globeButton.setImage(UIImage(systemName: "globe"), for: .normal)
        globeButton.widthAnchor.constraint(equalToConstant: 46).isActive = true
        globeButton.addTarget(self, action: #selector(handleNextKeyboard), for: .touchUpInside)

        styleKey(spaceButton, background: Palette.key)
        spaceButton.setTitle("space", for: .normal)
        spaceButton.titleLabel?.font = .systemFont(ofSize: 15, weight: .regular)
        spaceButton.addTarget(self, action: #selector(handleSpace), for: .touchUpInside)

        styleKey(returnButton, background: Palette.keySecondary)
        returnButton.setTitle("Return", for: .normal)
        returnButton.titleLabel?.font = .systemFont(ofSize: 14, weight: .medium)
        returnButton.widthAnchor.constraint(equalToConstant: 78).isActive = true
        returnButton.addTarget(self, action: #selector(handleReturn), for: .touchUpInside)

        styleKey(deleteButton, background: Palette.keySecondary)
        deleteButton.setImage(UIImage(systemName: "delete.left"), for: .normal)
        deleteButton.widthAnchor.constraint(equalToConstant: 54).isActive = true
        deleteButton.addTarget(self, action: #selector(handleDeleteTap), for: .touchUpInside)
        let longPress = UILongPressGestureRecognizer(target: self, action: #selector(handleDeleteLongPress(_:)))
        longPress.minimumPressDuration = 0.35
        deleteButton.addGestureRecognizer(longPress)

        row.addArrangedSubview(globeButton)
        row.addArrangedSubview(spaceButton)
        row.addArrangedSubview(returnButton)
        row.addArrangedSubview(deleteButton)

        rootStack.addArrangedSubview(row)
    }

    private func styleKey(_ button: UIButton, background: UIColor) {
        button.backgroundColor = background
        button.tintColor = Palette.primaryText
        button.setTitleColor(Palette.primaryText, for: .normal)
        button.layer.cornerRadius = 9
        button.layer.borderWidth = 0.5
        button.layer.borderColor = Palette.border.cgColor
    }

    // MARK: - IPC Observation

    private func startObserving() {
        stopObserving()
        stateObserver = bridge.observeStateChanges { [weak self] in
            Task { @MainActor [weak self] in
                self?.reloadFromBridge(allowInsertion: true, isInitialAppear: false)
            }
        }
        // Gentle fallback poll for warm-session staleness detection & smooth updates.
        refreshTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            self?.reloadFromBridge(allowInsertion: true, isInitialAppear: false)
        }
        pulseTimer = Timer.scheduledTimer(withTimeInterval: 0.45, repeats: true) { [weak self] _ in
            self?.animateStatusPulseIfNeeded()
        }
    }

    private func stopObserving() {
        stateObserver?.cancel()
        stateObserver = nil
        refreshTimer?.invalidate()
        refreshTimer = nil
        pulseTimer?.invalidate()
        pulseTimer = nil
    }

    private func reloadFromBridge(allowInsertion: Bool, isInitialAppear: Bool) {
        let groupOK = bridge.appGroupStatus.isAvailable
        let fullAccess = hasFullAccess

        if let openFailureMessage {
            bannerContainer.isHidden = false
            bannerLabel.text = openFailureMessage
        } else if !fullAccess {
            bannerContainer.isHidden = false
            bannerLabel.text = "Full Access is off — enable Settings → Keyboards → Local Typeless → Allow Full Access for live background dictation."
        } else if !groupOK {
            bannerContainer.isHidden = false
            bannerLabel.text = "Shared App Group unavailable after re-signing. Tap Voice to open app, then use Paste."
        } else {
            bannerContainer.isHidden = true
        }
        updatePreferredHeight()

        if let settings = bridge.readSettings() {
            latestSettings = settings
            availablePresets = PromptPreset.builtIn + settings.customPrompts
        } else {
            availablePresets = PromptPreset.builtIn
        }

        if let state = bridge.readState() {
            latestState = state
            if allowInsertion && fullAccess && groupOK {
                applyTranscriptToProxyIfNeeded(state, isInitialAppear: isInitialAppear)
            }
        }

        renderState()
    }

    private func publishKeyboardHeartbeat() {
        let heartbeat = KeyboardHeartbeat(
            lastSeenAt: Date(),
            hasFullAccess: hasFullAccess,
            lastCommittedSessionID: lastCommittedSessionID
        )
        bridge.writeKeyboardHeartbeat(heartbeat)
    }

    private func updateUndoButtonState() {
        let enabled = lastInsertedLengthForUndo > 0
        undoButton.isEnabled = enabled
        undoButton.alpha = enabled ? 1.0 : 0.45
    }

    private var isHostWarm: Bool {
        latestState.isHeartbeatFresh(timeout: Self.warmStaleThresholdSeconds)
    }

    private func renderState() {
        let warm = isHostWarm
        let activePresetID = latestState.selectedPresetID.isEmpty ? latestSettings.selectedPresetID : latestState.selectedPresetID
        let preset = availablePresets.first(where: { $0.id == activePresetID }) ?? PromptPreset.builtIn.first
        updatePillTitle(presetButton, title: shortPresetLabel(preset?.name ?? "EN"))

        updateUndoButtonState()

        switch latestState.phase {
        case .listening:
            statusDot.backgroundColor = Palette.coral
            statusLabel.text = "Listening"
            voiceButton.backgroundColor = Palette.coral
            voiceIconView.image = UIImage(systemName: "stop.fill")
            voiceTitleLabel.text = "Stop & Tidy"
            voiceSubtitleLabel.text = "Tap when finished speaking"
            updateWaveform(level: latestState.audioLevel, active: true)
            previewLabel.text = latestState.rawTranscript.isEmpty ? "Listening..." : latestState.rawTranscript
            previewLabel.textColor = Palette.primaryText

        case .transcribing:
            statusDot.backgroundColor = Palette.indigo
            statusLabel.text = "Transcribing"
            voiceButton.backgroundColor = Palette.indigo
            voiceIconView.image = UIImage(systemName: "waveform")
            voiceTitleLabel.text = "Transcribing..."
            voiceSubtitleLabel.text = "Running Qwen3-ASR on ANE"
            updateWaveform(level: 0.35, active: true)
            previewLabel.text = latestState.rawTranscript.isEmpty ? "Processing audio..." : latestState.rawTranscript
            previewLabel.textColor = Palette.primaryText

        case .tidying:
            statusDot.backgroundColor = Palette.violet
            statusLabel.text = "Tidying"
            voiceButton.backgroundColor = Palette.violet
            voiceIconView.image = UIImage(systemName: "sparkles")
            voiceTitleLabel.text = "Tidying..."
            voiceSubtitleLabel.text = "Polishing on Neural Engine"
            updateWaveform(level: 0.25, active: true)
            previewLabel.text = latestState.rawTranscript.isEmpty ? "Cleaning phrasing..." : latestState.rawTranscript
            previewLabel.textColor = Palette.primaryText

        case .warmingUp:
            statusDot.backgroundColor = Palette.amber
            statusLabel.text = "Warming ANE"
            voiceButton.backgroundColor = Palette.amber
            voiceIconView.image = UIImage(systemName: "flame.fill")
            voiceTitleLabel.text = "Warming Up..."
            voiceSubtitleLabel.text = "First compile may take ~2 min"
            updateWaveform(level: 0.15, active: false)
            previewLabel.text = "Preparing models in host app..."
            previewLabel.textColor = Palette.secondaryText

        case .ready:
            statusDot.backgroundColor = warm ? Palette.emerald : Palette.indigo
            statusLabel.text = warm ? "Ready · Warm" : "Ready"
            voiceButton.backgroundColor = warm ? Palette.emerald : Palette.indigo
            voiceIconView.image = UIImage(systemName: "mic.fill")
            voiceTitleLabel.text = warm ? "Tap to Dictate" : "Open & Dictate"
            voiceSubtitleLabel.text = warm ? "Inserted automatically" : "Tap to resume warm session"
            updateWaveform(level: 0, active: false)
            if !latestState.finalText.isEmpty {
                previewLabel.text = latestState.finalText
                previewLabel.textColor = Palette.primaryText
            } else {
                previewLabel.text = "Tap the voice bar to dictate"
                previewLabel.textColor = Palette.secondaryText
            }

        case .error:
            statusDot.backgroundColor = Palette.coral
            statusLabel.text = "Error"
            voiceButton.backgroundColor = Palette.coral.withAlphaComponent(0.9)
            voiceIconView.image = UIImage(systemName: "exclamationmark.triangle.fill")
            voiceTitleLabel.text = "Open App to Fix"
            voiceSubtitleLabel.text = latestState.errorMessage ?? "Tap to inspect status"
            updateWaveform(level: 0, active: false)
            previewLabel.text = latestState.errorMessage ?? "Dictation failed"
            previewLabel.textColor = Palette.coral

        case .idle:
            statusDot.backgroundColor = warm ? Palette.emerald : Palette.amber
            statusLabel.text = warm ? "Ready · Warm" : "Cold · Switch"
            voiceButton.backgroundColor = warm ? Palette.emerald : Palette.indigo
            voiceIconView.image = UIImage(systemName: "mic.fill")
            voiceTitleLabel.text = warm ? "Tap to Dictate" : "Open & Dictate"
            voiceSubtitleLabel.text = warm ? "Stay in this app · ANE ready" : "Launches host app once to warm"
            updateWaveform(level: 0, active: false)
            previewLabel.text = latestState.finalText.isEmpty ? "Tap the voice bar to dictate" : latestState.finalText
            previewLabel.textColor = latestState.finalText.isEmpty ? Palette.secondaryText : Palette.primaryText
        }
    }

    private func updatePillTitle(_ button: UIButton, title: String) {
        var config = button.configuration
        config?.title = title
        button.configuration = config
    }

    private func shortPresetLabel(_ name: String) -> String {
        if name.count <= 8 { return name }
        return String(name.prefix(7)) + "…"
    }

    private func updateWaveform(level: Float, active: Bool) {
        let clamped = max(0, min(1, CGFloat(level)))
        let weights: [CGFloat] = [0.45, 0.78, 1.0, 0.72, 0.42]
        UIView.animate(withDuration: 0.14, delay: 0, options: [.beginFromCurrentState, .curveEaseOut]) {
            for (idx, hc) in self.waveformHeightConstraints.enumerated() {
                let target: CGFloat = active ? (8 + 26 * clamped * weights[idx]) : (6 + 5 * weights[idx])
                hc.constant = target
            }
            self.waveformStack.layoutIfNeeded()
        }
    }

    private func animateStatusPulseIfNeeded() {
        let shouldPulse = latestState.phase == .listening || latestState.phase == .transcribing || latestState.phase == .tidying
        guard shouldPulse else {
            statusDot.alpha = 1.0
            return
        }
        pulseToggle.toggle()
        UIView.animate(withDuration: 0.35) {
            self.statusDot.alpha = self.pulseToggle ? 0.35 : 1.0
        }
    }

    // MARK: - Transcript Auto-Insertion & Deduplication

    private func applyTranscriptToProxyIfNeeded(_ state: DictationState, isInitialAppear: Bool) {
        if state.phase == .idle || state.phase == .error {
            if activeInsertionSessionID != nil && !activeInsertedText.isEmpty {
                if state.lastOutcome?.kind == .cancelled {
                    for _ in 0..<activeInsertedText.count {
                        textDocumentProxy.deleteBackward()
                    }
                    lastInsertedLengthForUndo = 0
                }
                activeInsertionSessionID = nil
                activeInsertedText = ""
                updateUndoButtonState()
            }
            return
        }

        guard !state.sessionID.isEmpty else { return }

        if state.phase == .ready {
            guard state.sessionID != lastCommittedSessionID else { return }
            if isInitialAppear {
                let age = Date().timeIntervalSince(state.updatedAt)
                if age > Self.readyAutoInsertMaxAgeSeconds {
                    return
                }
            }
            let textToInsert = state.finalText.isEmpty ? state.rawTranscript : state.finalText
            guard !textToInsert.isEmpty else { return }

            replaceActiveText(with: textToInsert)
            lastCommittedSessionID = state.sessionID
            bridge.writeLastCommittedSessionID(state.sessionID)
            publishKeyboardHeartbeat()
            lastInsertedLengthForUndo = textToInsert.count
            activeInsertionSessionID = nil
            activeInsertedText = ""
            updateUndoButtonState()
            return
        }

        if state.phase == .listening || state.phase == .transcribing {
            guard !state.rawTranscript.isEmpty else { return }
            if activeInsertionSessionID != state.sessionID {
                activeInsertionSessionID = state.sessionID
                activeInsertedText = ""
            }
            replaceActiveText(with: state.rawTranscript)
        }
    }

    private func replaceActiveText(with newText: String) {
        guard newText != activeInsertedText else { return }
        if !activeInsertedText.isEmpty && newText.hasPrefix(activeInsertedText) {
            let suffix = String(newText.dropFirst(activeInsertedText.count))
            textDocumentProxy.insertText(suffix)
        } else {
            for _ in 0..<activeInsertedText.count {
                textDocumentProxy.deleteBackward()
            }
            textDocumentProxy.insertText(newText)
        }
        activeInsertedText = newText
        lastInsertedLengthForUndo = newText.count
        updateUndoButtonState()
    }

    // MARK: - Actions

    @objc private func handleVoiceBarDown() {
        UIView.animate(withDuration: 0.1) {
            self.voiceButton.transform = CGAffineTransform(scaleX: 0.985, y: 0.985)
        }
    }

    @objc private func handleVoiceBarUp() {
        UIView.animate(withDuration: 0.15) {
            self.voiceButton.transform = .identity
        }
    }

    @objc private func handleVoiceBarTap() {
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        openFailureMessage = nil
        publishKeyboardHeartbeat()

        if latestState.phase == .error || !hasFullAccess || !bridge.appGroupStatus.isAvailable || !isHostWarm {
            openHostApp(SharedConstants.dictateURL)
            return
        }

        let cmd = DictationCommand(action: .toggle)
        guard bridge.writeCommand(cmd) else {
            openFailureMessage = "Could not send command to host app. Tap again to open Local Typeless."
            showBannerImmediately(openFailureMessage!)
            return
        }
        // Optimistic feedback while host app transitions state.
        voiceSubtitleLabel.text = latestState.phase == .listening ? "Stopping..." : "Starting..."
    }

    @objc private func handleCyclePreset() {
        guard !availablePresets.isEmpty else { return }
        UIImpactFeedbackGenerator(style: .light).impactOccurred()

        let currentID = latestState.selectedPresetID.isEmpty ? latestSettings.selectedPresetID : latestState.selectedPresetID
        let currentIndex = availablePresets.firstIndex(where: { $0.id == currentID }) ?? 0
        let next = availablePresets[(currentIndex + 1) % availablePresets.count]
        latestSettings.selectedPresetID = next.id
        latestState.selectedPresetID = next.id
        updatePillTitle(presetButton, title: shortPresetLabel(next.name))
        if hasFullAccess && bridge.appGroupStatus.isAvailable {
            bridge.writeSettings(latestSettings)
            bridge.writeCommand(DictationCommand(action: .setPreset, presetID: next.id))
        }
    }

    @objc private func handlePasteLast() {
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        let candidate: String? = {
            if hasFullAccess, !latestState.finalText.isEmpty { return latestState.finalText }
            if hasFullAccess, !latestState.rawTranscript.isEmpty { return latestState.rawTranscript }
            if hasFullAccess { return UIPasteboard.general.string }
            return nil
        }()
        guard let text = candidate, !text.isEmpty else { return }
        textDocumentProxy.insertText(text)
        lastInsertedLengthForUndo = text.count
        activeInsertionSessionID = nil
        activeInsertedText = ""
        updateUndoButtonState()
    }

    @objc private func handleUndoInsert() {
        guard lastInsertedLengthForUndo > 0 else { return }
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
        for _ in 0..<lastInsertedLengthForUndo {
            textDocumentProxy.deleteBackward()
        }
        lastInsertedLengthForUndo = 0
        activeInsertionSessionID = nil
        activeInsertedText = ""
        updateUndoButtonState()
    }

    @objc private func handleNextKeyboard() {
        advanceToNextInputMode()
    }

    @objc private func handleSpace() {
        textDocumentProxy.insertText(" ")
        activeInsertionSessionID = nil
        activeInsertedText = ""
        lastInsertedLengthForUndo = 0
        updateUndoButtonState()
    }

    @objc private func handleReturn() {
        textDocumentProxy.insertText("\n")
        activeInsertionSessionID = nil
        activeInsertedText = ""
        lastInsertedLengthForUndo = 0
        updateUndoButtonState()
    }

    @objc private func handleDeleteTap() {
        textDocumentProxy.deleteBackward()
        activeInsertionSessionID = nil
        activeInsertedText = ""
        if lastInsertedLengthForUndo > 0 {
            lastInsertedLengthForUndo -= 1
            updateUndoButtonState()
        }
    }

    @objc private func handleDeleteLongPress(_ gesture: UILongPressGestureRecognizer) {
        switch gesture.state {
        case .began:
            stopDeleteRepeat()
            deleteRepeatTimer = Timer.scheduledTimer(withTimeInterval: 0.085, repeats: true) { [weak self] _ in
                guard let self else { return }
                self.textDocumentProxy.deleteBackward()
                self.activeInsertionSessionID = nil
                self.activeInsertedText = ""
                if self.lastInsertedLengthForUndo > 0 {
                    self.lastInsertedLengthForUndo -= 1
                    self.updateUndoButtonState()
                }
            }
        case .ended, .cancelled, .failed:
            stopDeleteRepeat()
        default:
            break
        }
    }

    private func stopDeleteRepeat() {
        deleteRepeatTimer?.invalidate()
        deleteRepeatTimer = nil
    }

    private func updateReturnKeyTitle() {
        let label: String
        switch textDocumentProxy.returnKeyType {
        case .go: label = "Go"
        case .google, .search, .yahoo: label = "Search"
        case .join: label = "Join"
        case .next: label = "Next"
        case .route: label = "Route"
        case .send: label = "Send"
        case .done: label = "Done"
        case .emergencyCall: label = "Call"
        case .continue: label = "Continue"
        default: label = "Return"
        }
        returnButton.setTitle(label, for: .normal)
    }

    // MARK: - Responder-Chain URL Opening

    private func showBannerImmediately(_ message: String) {
        bannerContainer.isHidden = false
        bannerLabel.text = message
        updatePreferredHeight()
    }

    private func openHostApp(_ url: URL) {
        var responder: UIResponder? = self
        let modernSelector = NSSelectorFromString("openURL:options:completionHandler:")
        let legacySelector = NSSelectorFromString("openURL:")

        let completion: @convention(block) (Bool) -> Void = { [weak self] success in
            DispatchQueue.main.async {
                guard let self, !success else { return }
                let message = "Couldn't open Local Typeless automatically. Open the app manually to start dictation."
                self.openFailureMessage = message
                self.showBannerImmediately(message)
            }
        }

        while let current = responder {
            if current.responds(to: modernSelector) {
                typealias OpenURLFunc = @convention(c) (AnyObject, Selector, NSURL, NSDictionary, (@convention(block) (Bool) -> Void)?) -> Void
                if let imp = current.method(for: modernSelector) {
                    let fn = unsafeBitCast(imp, to: OpenURLFunc.self)
                    fn(current, modernSelector, url as NSURL, [:], completion)
                    return
                }
            }
            if current.responds(to: legacySelector) {
                _ = current.perform(legacySelector, with: url)
                return
            }
            responder = current.next
        }

        if let extensionContext {
            extensionContext.open(url, completionHandler: { [weak self] success in
                DispatchQueue.main.async {
                    guard let self, !success else { return }
                    let message = "Couldn't open Local Typeless automatically. Open the app manually to start dictation."
                    self.openFailureMessage = message
                    self.showBannerImmediately(message)
                }
            })
        } else {
            let message = "Couldn't open Local Typeless automatically. Open the app manually to start dictation."
            openFailureMessage = message
            showBannerImmediately(message)
        }
    }
}
