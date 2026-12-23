import LocalTypelessEngine
import LocalTypelessIPC
import SwiftUI

struct DictateView: View {
    @EnvironmentObject private var coordinator: AppCoordinator

    @State private var showHistorySheet = false
    @State private var selectedWordIndex: Int?
    @State private var showAlternativesPopover = false

    private var pipeline: VoicePipeline { coordinator.pipeline }

    private var hasTranscript: Bool {
        !coordinator.displayedText.isEmpty || !pipeline.rawTranscript.isEmpty
    }

    private var activeNonSuccessOutcome: DictationOutcome? {
        guard let outcome = coordinator.lastOutcome ?? pipeline.lastOutcome,
              outcome.kind != .success else {
            return nil
        }
        return outcome
    }

    private var shouldShowTranscriptCard: Bool {
        hasTranscript || (activeNonSuccessOutcome == nil && pipeline.errorMessage?.isEmpty == false)
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 18) {
                    statusBanner
                        .padding(.horizontal, 16)

                    presetCarousel

                    heroOrbSection
                        .padding(.horizontal, 16)

                    if shouldShowTranscriptCard {
                        transcriptCard
                            .padding(.horizontal, 16)
                    } else {
                        statusOutcomeCard
                            .padding(.horizontal, 16)
                    }

                    if !coordinator.history.isEmpty {
                        recentHistorySection
                            .padding(.horizontal, 16)
                    }
                }
                .padding(.top, 8)
                .padding(.bottom, 28)
            }
            .background(LTTheme.background)
            .navigationTitle("Local Typeless")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        coordinator.toggleWarmSession()
                    } label: {
                        Image(systemName: pipeline.isWarm ? "flame.fill" : "snowflake")
                            .font(.body.weight(.medium))
                            .foregroundStyle(pipeline.isWarm ? LTTheme.emerald : LTTheme.amber)
                    }
                    .accessibilityLabel(pipeline.isWarm ? "Pause warm session" : "Warm Neural Engine")
                }

                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showHistorySheet = true
                    } label: {
                        Image(systemName: "clock.arrow.circlepath")
                            .font(.body.weight(.medium))
                    }
                    .accessibilityLabel("History")
                }
            }
            .sheet(isPresented: $showHistorySheet) {
                HistoryView()
                    .environmentObject(coordinator)
            }
        }
    }

    // MARK: - Status / Memory Pill Banner

    private var statusBanner: some View {
        HStack(spacing: 8) {
            if !coordinator.isASRInstalled {
                Button {
                    coordinator.selectedTab = .models
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "arrow.down.circle.fill")
                            .foregroundStyle(LTTheme.amber)
                        Text("Download Qwen3-ASR to begin")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.primary)
                        Spacer()
                        Image(systemName: "chevron.right")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 9)
                    .background(LTTheme.amber.opacity(0.13), in: RoundedRectangle(cornerRadius: 12))
                }
                .buttonStyle(.plain)
            } else {
                HStack(spacing: 7) {
                    HStack(spacing: 4) {
                        Circle()
                            .fill(pipeline.isWarm ? LTTheme.emerald : LTTheme.amber)
                            .frame(width: 6, height: 6)
                        Text(pipeline.isWarm ? "Warm" : "Cold")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(pipeline.isWarm ? LTTheme.emerald : LTTheme.amber)
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(
                        (pipeline.isWarm ? LTTheme.emerald : LTTheme.amber).opacity(0.14),
                        in: Capsule()
                    )

                    Text(statusSummaryText)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    if pipeline.memoryAvailableMB > 0 {
                        Text("\(pipeline.memoryAvailableMB) MB")
                            .font(.caption2.monospacedDigit().weight(.medium))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    if let remaining = coordinator.warmRemainingSeconds, pipeline.isWarm {
                        Text("· \(remaining / 60)m")
                            .font(.caption2.monospacedDigit().weight(.medium))
                            .foregroundStyle(LTTheme.emerald)
                            .lineLimit(1)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(LTTheme.cardBackground, in: Capsule())
            }
        }
    }

    private var statusSummaryText: String {
        if let compiling = pipeline.compileStatusMessage, !compiling.isEmpty {
            return compiling
        }
        if coordinator.settings.asrOnlyMode {
            return pipeline.isASRLoaded ? "ASR-only · ANE loaded" : "ASR-only mode"
        }
        if !coordinator.settings.autoTidyEnabled {
            return pipeline.isASRLoaded ? "ASR loaded · Auto-tidy off" : "Auto-tidy off"
        }
        if pipeline.isWarm {
            return "ANE warm · Keyboard ready"
        }
        if pipeline.isASRLoaded && pipeline.isTidyLoaded {
            return "ASR + Tidy loaded"
        }
        if pipeline.isASRLoaded {
            return "ASR loaded on ANE"
        }
        return "On-device Neural Engine"
    }

    // MARK: - Preset Carousel

    private var presetCarousel: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(coordinator.allPresets) { preset in
                    let isSelected = preset.id == coordinator.settings.selectedPresetID
                    Button {
                        coordinator.selectPreset(preset)
                    } label: {
                        VStack(alignment: .leading, spacing: 1) {
                            Text(preset.name)
                                .font(.subheadline.weight(.semibold))
                                .lineLimit(1)
                            if !preset.localizedSubtitle.isEmpty {
                                Text(preset.localizedSubtitle)
                                    .font(.caption2)
                                    .lineLimit(1)
                                    .opacity(isSelected ? 0.88 : 0.72)
                            }
                        }
                        .fixedSize(horizontal: true, vertical: false)
                        .foregroundStyle(isSelected ? .white : .primary)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(
                            isSelected ? LTTheme.indigo : LTTheme.cardBackground,
                            in: Capsule()
                        )
                        .overlay(
                            Capsule()
                                .strokeBorder(Color.primary.opacity(isSelected ? 0 : 0.08), lineWidth: 0.7)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
        }
        .contentMargins(.horizontal, 16, for: .scrollContent)
    }

    // MARK: - Hero Voice Orb

    private var heroOrbSection: some View {
        VStack(spacing: 12) {
            VoiceOrbView(
                phase: pipeline.phase,
                isWarm: pipeline.isWarm,
                audioLevel: pipeline.audioLevel
            ) {
                coordinator.toggleDictation()
            }

            WaveformBarsView(
                level: pipeline.audioLevel,
                isActive: pipeline.phase == .listening,
                tint: LTTheme.phaseColor(pipeline.phase, isWarm: pipeline.isWarm)
            )

            VStack(spacing: 3) {
                Text(LTTheme.phaseLabel(pipeline.phase, isWarm: pipeline.isWarm))
                    .font(.headline.weight(.semibold))
                Text(heroSubtitle)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 12)
            }

            if pipeline.phase == .listening {
                Button("Cancel", role: .destructive) {
                    coordinator.cancelDictation()
                }
                .font(.caption.weight(.semibold))
                .padding(.top, 2)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 14)
        .background(LTTheme.cardBackground, in: RoundedRectangle(cornerRadius: 24, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.05), lineWidth: 0.8)
        )
    }

    private var heroSubtitle: String {
        switch pipeline.phase {
        case .idle:
            return pipeline.isWarm ? "Ready for instant capture — here or in keyboard" : "Tap to speak naturally · 100% on-device"
        case .warmingUp:
            return pipeline.compileStatusMessage ?? "First compile can take ~2 minutes"
        case .listening:
            let s = max(0, Int(coordinator.elapsedRecordingSeconds))
            return String(format: "%d:%02d · Tap orb to stop & tidy", s / 60, s % 60)
        case .transcribing:
            return "Decoding speech with Qwen3-ASR on ANE..."
        case .tidying:
            return "Polishing phrasing with Qwen3.5-0.8B..."
        case .ready:
            return pipeline.detectedLanguage.isEmpty ? "Finished" : "Detected: \(pipeline.detectedLanguage)"
        case .error:
            return pipeline.errorMessage ?? "Tap orb to retry"
        }
    }

    // MARK: - Empty / Outcome Status Card (Never Blank Void)

    private var statusOutcomeCard: some View {
        let outcome = coordinator.lastOutcome ?? pipeline.lastOutcome
        return Group {
            if let outcome, outcome.kind != .success {
                let tint = outcomeColor(outcome.kind)
                VStack(alignment: .leading, spacing: 10) {
                    HStack(alignment: .top, spacing: 10) {
                        Image(systemName: outcomeIcon(outcome.kind))
                            .font(.body.weight(.semibold))
                            .foregroundStyle(tint)
                            .padding(.top, 1)

                        VStack(alignment: .leading, spacing: 3) {
                            Text(outcomeTitle(outcome.kind))
                                .font(.subheadline.weight(.semibold))
                            Text(outcome.message)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            if let err = pipeline.errorMessage,
                               !err.isEmpty,
                               err != outcome.message,
                               !(outcome.detail?.contains(err) ?? false) {
                                Text(err)
                                    .font(.caption)
                                    .foregroundStyle(LTTheme.coral)
                                    .textSelection(.enabled)
                            }
                            if let detail = outcome.detail, !detail.isEmpty {
                                Text(detail)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                    .textSelection(.enabled)
                            }
                        }
                        Spacer(minLength: 0)
                    }

                    if let stats = pipeline.lastCaptureStats {
                        Text(formatCaptureStats(stats))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(LTTheme.elevatedSurface, in: RoundedRectangle(cornerRadius: 10))
                    }

                    HStack(spacing: 10) {
                        actionChip(title: "Copy Log", systemImage: "doc.on.doc") {
                            coordinator.copyDiagnosticsReport()
                        }

                        actionChip(title: "Details", systemImage: "stethoscope") {
                            coordinator.openDiagnosticsLog()
                        }
                    }
                }
                .padding(14)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(LTTheme.cardBackground, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 18, style: .continuous)
                        .strokeBorder(tint.opacity(0.28), lineWidth: 0.9)
                )
            } else {
                HStack(spacing: 12) {
                    Image(systemName: pipeline.phase == .listening ? "waveform.circle.fill" : "lock.shield.fill")
                        .font(.title3)
                        .foregroundStyle(pipeline.phase == .listening ? LTTheme.coral : LTTheme.indigo)
                    Text(
                        pipeline.phase == .listening
                            ? (pipeline.audioLevel <= 0.0005
                                ? "Waiting for microphone signal…"
                                : "Listening — live preview will appear as you speak.")
                            : "Tap the orb and speak — audio stays on your iPhone"
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(14)
                .background(LTTheme.cardBackground, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .strokeBorder(Color.primary.opacity(0.05), lineWidth: 0.8)
                )
            }
        }
    }

    private func outcomeTitle(_ kind: DictationOutcomeKind) -> String {
        switch kind {
        case .success: return "Done"
        case .noAudioReceived: return "No Audio Received"
        case .tooShort: return "Recording Too Short"
        case .tooQuiet: return "Audio Too Quiet"
        case .emptyASR: return "No Speech Detected"
        case .cancelled: return "Cancelled"
        case .failed: return "Dictation Failed"
        }
    }

    private func outcomeIcon(_ kind: DictationOutcomeKind) -> String {
        switch kind {
        case .success: return "checkmark.circle.fill"
        case .noAudioReceived: return "mic.slash.fill"
        case .tooShort: return "timer"
        case .tooQuiet: return "speaker.slash.fill"
        case .emptyASR: return "text.badge.xmark"
        case .cancelled: return "xmark.circle.fill"
        case .failed: return "exclamationmark.triangle.fill"
        }
    }

    private func outcomeColor(_ kind: DictationOutcomeKind) -> Color {
        switch kind {
        case .success: return LTTheme.emerald
        case .cancelled: return .secondary
        case .tooShort, .tooQuiet, .emptyASR: return LTTheme.amber
        case .noAudioReceived, .failed: return LTTheme.coral
        }
    }

    private func formatCaptureStats(_ stats: AudioCaptureStats) -> String {
        String(
            format: "%.1f s · peak %.3f · rms %.3f · taps %d",
            stats.durationSeconds,
            stats.peak,
            stats.rms,
            stats.tapCallbackCount
        )
    }

    // MARK: - Transcript Card (Raw vs Tidied + Word Alternatives)

    private var transcriptCard: some View {
        let alternatives = coordinator.activeAlternatives.isEmpty ? pipeline.alternatives : coordinator.activeAlternatives
        return VStack(alignment: .leading, spacing: 12) {
            if hasTranscript {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) {
                        cleanRawPicker
                        Spacer(minLength: 8)
                        latencyBadges
                    }

                    VStack(alignment: .leading, spacing: 8) {
                        cleanRawPicker
                        latencyBadges
                    }
                }
            }

            if let err = pipeline.errorMessage, !err.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    Label(err, systemImage: "exclamationmark.triangle.fill")
                        .font(.footnote)
                        .foregroundStyle(LTTheme.coral)
                        .textSelection(.enabled)

                    if let stats = pipeline.lastCaptureStats, !hasTranscript {
                        Text(formatCaptureStats(stats))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }

                    if !hasTranscript {
                        HStack(spacing: 10) {
                            actionChip(title: "Copy Log", systemImage: "doc.on.doc") {
                                coordinator.copyDiagnosticsReport()
                            }
                            actionChip(title: "Details", systemImage: "stethoscope") {
                                coordinator.openDiagnosticsLog()
                            }
                        }
                    }
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(LTTheme.coral.opacity(0.1), in: RoundedRectangle(cornerRadius: 12))
            }

            if hasTranscript && coordinator.showRawComparison && !pipeline.rawTranscript.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("RAW")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Text(pipeline.rawTranscript)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                        .background(LTTheme.elevatedSurface, in: RoundedRectangle(cornerRadius: 12))

                    Text("TIDIED")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(LTTheme.indigo)
                        .padding(.top, 2)
                }
            }

            if !coordinator.displayedText.isEmpty {
                Text(coordinator.displayedText)
                    .font(.body)
                    .lineSpacing(4)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            // Interactive top-K uncertain word alternatives
            if hasTranscript && alternatives.contains(where: { $0.count > 1 }) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Tap uncertain words to swap")
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(.secondary)

                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(Array(alternatives.enumerated()), id: \.offset) { index, group in
                                if group.count > 1, let primary = group.first {
                                    Button {
                                        selectedWordIndex = index
                                        showAlternativesPopover = true
                                    } label: {
                                        HStack(spacing: 4) {
                                            Text(primary.token.trimmingCharacters(in: .whitespaces))
                                                .font(.caption.weight(.medium))
                                            Image(systemName: "chevron.down")
                                                .font(.system(size: 8, weight: .bold))
                                        }
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 5)
                                        .background(LTTheme.indigo.opacity(0.12), in: Capsule())
                                        .foregroundStyle(LTTheme.indigo)
                                    }
                                    .buttonStyle(.plain)
                                    .popover(isPresented: Binding(
                                        get: { showAlternativesPopover && selectedWordIndex == index },
                                        set: { if !$0 { showAlternativesPopover = false } }
                                    )) {
                                        VStack(alignment: .leading, spacing: 6) {
                                            Text("Alternatives")
                                                .font(.caption.weight(.semibold))
                                                .foregroundStyle(.secondary)
                                                .padding(.horizontal, 6)
                                            ForEach(Array(group.enumerated()), id: \.offset) { _, option in
                                                Button {
                                                    coordinator.replaceWordAlternative(at: index, with: option)
                                                    showAlternativesPopover = false
                                                } label: {
                                                    HStack {
                                                        Text(option.token.trimmingCharacters(in: .whitespaces))
                                                            .font(.subheadline.weight(.medium))
                                                        Spacer()
                                                        Text("\(Int((option.probability * 100).rounded()))%")
                                                            .font(.caption.monospacedDigit())
                                                            .foregroundStyle(.secondary)
                                                    }
                                                    .padding(.horizontal, 8)
                                                    .padding(.vertical, 6)
                                                    .frame(minWidth: 160)
                                                }
                                                .buttonStyle(.plain)
                                            }
                                        }
                                        .padding(10)
                                        .presentationCompactAdaptation(.popover)
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if hasTranscript {
                Divider()

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        actionChip(title: "Copy", systemImage: "doc.on.doc") {
                            coordinator.copyText(coordinator.displayedText)
                        }

                        if !coordinator.displayedText.isEmpty {
                            ShareLink(item: coordinator.displayedText) {
                                Label("Share", systemImage: "square.and.arrow.up")
                                    .font(.caption.weight(.semibold))
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 7)
                                    .background(LTTheme.elevatedSurface, in: Capsule())
                            }
                            .foregroundStyle(.primary)
                        }

                        actionChip(title: "Re-tidy", systemImage: "sparkles") {
                            Task { await coordinator.reTidyCurrentTranscript() }
                        }

                        actionChip(title: "Save", systemImage: "bookmark") {
                            coordinator.saveDisplayedTextToHistory()
                        }
                    }
                }
            }
        }
        .padding(16)
        .background(LTTheme.cardBackground, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.05), lineWidth: 0.8)
        )
    }

    private var cleanRawPicker: some View {
        Picker("View", selection: Binding(
            get: { coordinator.showRawComparison },
            set: { value in
                coordinator.updateSettings { $0.showRawComparison = value }
            }
        )) {
            Text("Clean").tag(false)
            Text("Raw").tag(true)
        }
        .pickerStyle(.segmented)
        .frame(width: 148)
    }

    private var latencyBadges: some View {
        HStack(spacing: 6) {
            if pipeline.lastASRMs > 0 {
                MetricBadge(label: "ASR", value: "\(pipeline.lastASRMs)ms", tint: LTTheme.cyan)
                    .fixedSize()
            }
            if pipeline.lastTidyMs > 0 {
                MetricBadge(label: "Tidy", value: "\(pipeline.lastTidyMs)ms", tint: LTTheme.violet)
                    .fixedSize()
            }
        }
    }

    private func actionChip(title: String, systemImage: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .font(.caption.weight(.semibold))
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(LTTheme.elevatedSurface, in: Capsule())
        }
        .buttonStyle(.plain)
        .foregroundStyle(.primary)
    }

    // MARK: - Recent History Preview

    private var recentHistorySection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Recent")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Button("See All") {
                    showHistorySheet = true
                }
                .font(.caption.weight(.semibold))
            }
            .padding(.horizontal, 4)

            ForEach(coordinator.history.prefix(3)) { item in
                Button {
                    coordinator.copyText(item.finalText, label: "Copied from history")
                } label: {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(item.finalText)
                            .font(.subheadline)
                            .foregroundStyle(.primary)
                            .lineLimit(2)
                            .multilineTextAlignment(.leading)

                        HStack(spacing: 6) {
                            Text(item.createdAt, style: .relative)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            Spacer()
                            if item.asrMs > 0 {
                                MetricBadge(label: "ASR", value: "\(item.asrMs)ms", tint: LTTheme.cyan)
                            }
                            if item.tidyMs > 0 {
                                MetricBadge(label: "Tidy", value: "\(item.tidyMs)ms", tint: LTTheme.violet)
                            }
                        }
                    }
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(LTTheme.cardBackground, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                }
                .buttonStyle(.plain)
            }
        }
    }
}
