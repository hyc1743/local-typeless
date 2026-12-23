import LocalTypelessIPC
import SwiftUI
import UIKit

struct SettingsView: View {
    @EnvironmentObject private var coordinator: AppCoordinator

    @State private var newHotword = ""
    @State private var editingHotwordIndex: Int?
    @State private var editingHotwordText = ""
    @State private var showEditHotwordAlert = false

    @State private var showNewPresetSheet = false
    @State private var editingPreset: PromptPreset?

    @State private var showDiagnosticsLog = false
    @State private var diagnosticCount: Int = DiagnosticsLog.shared.count

    private let languages: [(id: String, label: String)] = [
        ("auto", "Auto Detect"),
        ("Chinese", "Chinese (中文)"),
        ("English", "English"),
        ("Japanese", "Japanese (日本語)"),
        ("Cantonese", "Cantonese (粤语)"),
        ("Korean", "Korean (한국어)")
    ]

    private let warmTimeoutOptions = [5, 15, 30, 60]

    var body: some View {
        NavigationStack {
            Form {
                speechSection
                memorySection
                hotwordsSection
                customPresetsSection
                diagnosticsSection
                setupChecklistSection
                aboutSection
            }
            .navigationTitle("Settings")
            .navigationDestination(isPresented: $showDiagnosticsLog) {
                DiagnosticsLogView()
                    .environmentObject(coordinator)
            }
            .onAppear {
                diagnosticCount = DiagnosticsLog.shared.count
                coordinator.keyboardHeartbeat = coordinator.bridge.readKeyboardHeartbeat()
                if coordinator.shouldOpenDiagnosticsLog {
                    coordinator.shouldOpenDiagnosticsLog = false
                    showDiagnosticsLog = true
                }
            }
            .onChange(of: coordinator.shouldOpenDiagnosticsLog) { _, shouldOpen in
                if shouldOpen {
                    coordinator.shouldOpenDiagnosticsLog = false
                    showDiagnosticsLog = true
                }
            }
            .onReceive(NotificationCenter.default.publisher(for: DiagnosticsLog.didAppendNotification).receive(on: RunLoop.main)) { _ in
                diagnosticCount = DiagnosticsLog.shared.count
            }
            .alert("Edit Hotword", isPresented: $showEditHotwordAlert) {
                TextField("Hotword or term", text: $editingHotwordText)
                    .textInputAutocapitalization(.never)
                Button("Save") {
                    saveEditedHotword()
                }
                Button("Cancel", role: .cancel) {
                    editingHotwordIndex = nil
                }
            }
            .sheet(isPresented: $showNewPresetSheet) {
                CustomPresetEditorSheet(existing: nil) { name, subtitle, prefix in
                    coordinator.addCustomPreset(name: name, subtitle: subtitle, prefixText: prefix)
                }
            }
            .sheet(item: $editingPreset) { preset in
                CustomPresetEditorSheet(existing: preset) { name, subtitle, prefix in
                    coordinator.updateCustomPreset(id: preset.id, name: name, subtitle: subtitle, prefixText: prefix)
                }
            }
        }
    }

    // MARK: - Speech & Tidy

    private var speechSection: some View {
        Section("Speech & Cleanup") {
            Picker("Language", selection: Binding(
                get: { coordinator.settings.preferredLanguage },
                set: { val in coordinator.updateSettings { $0.preferredLanguage = val } }
            )) {
                ForEach(languages, id: \.id) { lang in
                    Text(lang.label).tag(lang.id)
                }
            }

            Toggle("Auto-Tidy with Qwen3.5-0.8B", isOn: Binding(
                get: { coordinator.settings.autoTidyEnabled },
                set: { val in coordinator.updateSettings { $0.autoTidyEnabled = val } }
            ))

            Toggle("Auto-Copy Final Text", isOn: Binding(
                get: { coordinator.settings.autoCopyInApp },
                set: { val in coordinator.updateSettings { $0.autoCopyInApp = val } }
            ))

            Toggle("Show Raw vs Tidied by Default", isOn: Binding(
                get: { coordinator.settings.showRawComparison },
                set: { val in coordinator.updateSettings { $0.showRawComparison = val } }
            ))
        }
    }

    // MARK: - Memory & Warm Session

    private var memorySection: some View {
        Section {
            Toggle("ASR-Only Low-Memory Mode", isOn: Binding(
                get: { coordinator.settings.asrOnlyMode },
                set: { val in coordinator.setASROnlyMode(val) }
            ))

            Picker("Warm Session Idle Timeout", selection: Binding(
                get: { coordinator.settings.warmSessionIdleMinutes },
                set: { val in coordinator.updateSettings { $0.warmSessionIdleMinutes = val } }
            )) {
                ForEach(warmTimeoutOptions, id: \.self) { mins in
                    Text("\(mins) min").tag(mins)
                }
            }

            if coordinator.pipeline.isWarm {
                Button("Pause Warm Session", role: .destructive) {
                    coordinator.toggleWarmSession()
                }
            }
        } header: {
            Text("Memory & Background")
        } footer: {
            Text("Full ANE uses ~2.4–2.6 GB RAM. Enable ASR-Only Mode (~1.8 GB) on 8 GB devices or when free RAM is tight. Turning this on unloads Tidy immediately.")
        }
    }

    // MARK: - Hotwords

    private var hotwordsSection: some View {
        Section {
            HStack {
                TextField("Add custom term or name...", text: $newHotword)
                    .textInputAutocapitalization(.never)
                Button("Add") {
                    let trimmed = newHotword.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !trimmed.isEmpty else { return }
                    coordinator.updateSettings {
                        if !$0.hotwords.contains(trimmed) {
                            $0.hotwords.append(trimmed)
                        }
                    }
                    newHotword = ""
                }
                .fontWeight(.semibold)
                .disabled(newHotword.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }

            ForEach(Array(coordinator.settings.hotwords.enumerated()), id: \.offset) { index, word in
                Button {
                    editingHotwordIndex = index
                    editingHotwordText = word
                    showEditHotwordAlert = true
                } label: {
                    HStack {
                        Text(word)
                            .foregroundStyle(.primary)
                        Spacer()
                        Image(systemName: "pencil")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .onDelete { offsets in
                coordinator.updateSettings { $0.hotwords.remove(atOffsets: offsets) }
            }
        } header: {
            Text("Hotwords & Custom Terms")
        } footer: {
            Text("Tap any term to edit. Hints rare names, brands, or technical terms during speech recognition.")
        }
    }

    private func saveEditedHotword() {
        guard let index = editingHotwordIndex else { return }
        editingHotwordIndex = nil
        let trimmed = editingHotwordText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        coordinator.updateSettings {
            guard index < $0.hotwords.count else { return }
            if $0.hotwords.contains(where: { $0 == trimmed }) && $0.hotwords[index] != trimmed {
                $0.hotwords.remove(at: index)
            } else {
                $0.hotwords[index] = trimmed
            }
        }
    }

    // MARK: - Custom Prompt Presets

    private var customPresetsSection: some View {
        Section {
            ForEach(coordinator.settings.customPrompts) { preset in
                Button {
                    editingPreset = preset
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(preset.name)
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(.primary)
                            if !preset.localizedSubtitle.isEmpty {
                                Text(preset.localizedSubtitle)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Spacer()
                        Image(systemName: "chevron.right")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.tertiary)
                    }
                }
                .swipeActions {
                    Button(role: .destructive) {
                        coordinator.deleteCustomPreset(id: preset.id)
                    } label: {
                        Label("Delete", systemImage: "trash")
                    }
                }
            }

            Button {
                showNewPresetSheet = true
            } label: {
                Label("New Prompt Preset", systemImage: "plus.circle")
            }
        } header: {
            Text("Custom Prompt Presets")
        } footer: {
            Text("Tap any custom preset to edit. Qwen3.5-0.8B-Base uses few-shot completion format (`Spoken: ...\\nClean: ...`).")
        }
    }

    // MARK: - Signing & Diagnostics

    private var diagnosticsSection: some View {
        let status = coordinator.appGroupStatus
        let freeRAM = coordinator.availableMemoryMB > 0 ? coordinator.availableMemoryMB : coordinator.pipeline.memoryAvailableMB
        return Section {
            LabeledContent("App Group ID") {
                Text(status.resolvedGroupID ?? "Unavailable")
                    .font(.caption.monospaced())
                    .foregroundStyle(status.isAvailable ? .primary : LTTheme.amber)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }

            LabeledContent("Group Source") {
                Text(sourceLabel(status.source))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(status.isAvailable ? LTTheme.emerald : LTTheme.amber)
            }

            LabeledContent("Available RAM") {
                Text(freeRAM > 0 ? "\(freeRAM) MB" : "—")
                    .font(.caption.monospacedDigit().weight(.medium))
            }

            LabeledContent("Live Activities") {
                Text(LiveActivityManager.shared.isSupported ? "Enabled" : "Disabled / Stripped")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(LiveActivityManager.shared.isSupported ? LTTheme.emerald : .secondary)
            }

            NavigationLink {
                DiagnosticsLogView()
                    .environmentObject(coordinator)
            } label: {
                HStack {
                    Label("Diagnostics Log (\(diagnosticCount))", systemImage: "doc.text.magnifyingglass")
                        .font(.subheadline)
                    Spacer()
                }
            }

            Button {
                coordinator.copyDiagnosticsReport()
            } label: {
                Label("Copy Diagnostics Report", systemImage: "doc.on.doc")
                    .font(.subheadline)
            }

            Button {
                coordinator.refreshDiagnostics()
                diagnosticCount = DiagnosticsLog.shared.count
            } label: {
                Label("Refresh Diagnostics", systemImage: "arrow.clockwise")
                    .font(.subheadline)
            }
        } header: {
            Text("Signing & Diagnostics")
        } footer: {
            Text("App Group is resolved dynamically from `embedded.mobileprovision` so sideloaders (SideStore / AltStore / TrollStore) can rewrite IDs safely.")
        }
    }

    private func sourceLabel(_ source: AppGroupStatus.Source) -> String {
        switch source {
        case .provisioningProfile: return "embedded.mobileprovision"
        case .infoPlist: return "Info.plist"
        case .fallback: return "Default Fallback"
        case .unavailable: return "Unavailable"
        }
    }

    // MARK: - 3-Step Setup Checklist

    private var setupChecklistSection: some View {
        let heartbeat = coordinator.keyboardHeartbeat
        let keyboardAdded = heartbeat != nil
        let fullAccessOn = heartbeat?.hasFullAccess == true

        return Section {
            checklistRow(step: 1, title: "Download Qwen3-ASR-1.7B", subtitle: nil, done: coordinator.isASRInstalled)
            checklistRow(
                step: 2,
                title: "Add Local Typeless Keyboard",
                subtitle: keyboardAdded ? "Keyboard detected" : "Open it once after adding to verify",
                done: keyboardAdded
            )
            checklistRow(
                step: 3,
                title: "Enable \"Allow Full Access\"",
                subtitle: fullAccessOn ? "Full Access confirmed" : (keyboardAdded ? "Turn on Full Access in Keyboard settings" : "Verified automatically when keyboard opens"),
                done: fullAccessOn
            )

            Button {
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    UIApplication.shared.open(url)
                }
            } label: {
                Label("Open iOS Settings", systemImage: "gear")
                    .font(.subheadline.weight(.semibold))
            }

            Button {
                coordinator.isShowingOnboarding = true
            } label: {
                Label("Show Quick Guide", systemImage: "book")
                    .font(.subheadline)
            }
        } header: {
            Text("Keyboard Setup Checklist")
        } footer: {
            if let lastSeen = heartbeat?.lastSeenAt {
                Text("Last keyboard heartbeat: \(lastSeen, style: .relative) ago.")
            } else {
                Text("Step 2 and Step 3 update automatically when the Local Typeless keyboard runs.")
            }
        }
    }

    private func checklistRow(step: Int, title: String, subtitle: String?, done: Bool) -> some View {
        HStack(spacing: 10) {
            ZStack {
                Circle()
                    .fill((done ? LTTheme.emerald : LTTheme.indigo).opacity(0.15))
                    .frame(width: 24, height: 24)
                if done {
                    Image(systemName: "checkmark")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(LTTheme.emerald)
                } else {
                    Text("\(step)")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(LTTheme.indigo)
                }
            }
            VStack(alignment: .leading, spacing: 1) {
                Text(title)
                    .font(.subheadline)
                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    private var aboutSection: some View {
        Section("About") {
            LabeledContent("License", value: "Apache-2.0")
            LabeledContent("Inference", value: "100% On-Device ANE")
            LabeledContent("Requirements", value: "A17 Pro+ · iOS 27")
        }
    }
}

// MARK: - Diagnostics Log Viewer

struct DiagnosticsLogView: View {
    enum Filter: String, CaseIterable, Identifiable {
        case all = "All"
        case errors = "Errors"

        var id: String { rawValue }
    }

    @EnvironmentObject private var coordinator: AppCoordinator
    @State private var filter: Filter = .all
    @State private var entries: [DiagnosticEntry] = DiagnosticsLog.shared.snapshot()

    private var filteredEntries: [DiagnosticEntry] {
        switch filter {
        case .all: return entries
        case .errors: return entries.filter { $0.level == .error || $0.level == .warning }
        }
    }

    private var warningOrErrorCount: Int {
        entries.filter { $0.level == .error || $0.level == .warning }.count
    }

    var body: some View {
        VStack(spacing: 0) {
            Picker("Filter", selection: $filter) {
                Text("All (\(entries.count))").tag(Filter.all)
                Text("Warnings & Errors (\(warningOrErrorCount))").tag(Filter.errors)
            }
            .pickerStyle(.segmented)
            .padding(.horizontal, 16)
            .padding(.vertical, 10)

            Divider()

            if filteredEntries.isEmpty {
                ContentUnavailableView(
                    filter == .all ? "No Log Entries" : "No Warnings or Errors",
                    systemImage: filter == .all ? "doc.text" : "checkmark.shield",
                    description: Text(filter == .all ? "Runtime telemetry appears here as you use the app." : "No warnings or errors recorded.")
                )
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 6) {
                        ForEach(filteredEntries.reversed()) { entry in
                            Text(entry.formattedLine)
                                .font(.caption2.monospaced())
                                .foregroundStyle(color(for: entry.level))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(LTTheme.cardBackground, in: RoundedRectangle(cornerRadius: 8))
                        }
                    }
                    .padding(12)
                }
                .background(LTTheme.background)
            }
        }
        .navigationTitle("Diagnostics Log")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                Button {
                    coordinator.copyDiagnosticsReport()
                } label: {
                    Image(systemName: "doc.on.doc")
                }
                .accessibilityLabel("Copy Report")

                ShareLink(item: coordinator.buildDiagnosticsReport()) {
                    Image(systemName: "square.and.arrow.up")
                }
                .accessibilityLabel("Share Report")

                Button(role: .destructive) {
                    DiagnosticsLog.shared.clear()
                    entries = []
                } label: {
                    Image(systemName: "trash")
                }
                .accessibilityLabel("Clear Log")
                .disabled(entries.isEmpty)
            }
        }
        .onAppear {
            coordinator.refreshDiagnostics()
            entries = DiagnosticsLog.shared.snapshot()
        }
        .onReceive(NotificationCenter.default.publisher(for: DiagnosticsLog.didAppendNotification).receive(on: RunLoop.main)) { _ in
            entries = DiagnosticsLog.shared.snapshot()
        }
    }

    private func color(for level: DiagnosticLevel) -> Color {
        switch level {
        case .debug: return .secondary
        case .info: return .primary
        case .warning: return LTTheme.amber
        case .error: return LTTheme.coral
        }
    }
}

// MARK: - Custom Preset Editor

private struct CustomPresetEditorSheet: View {
    @Environment(\.dismiss) private var dismiss
    let existing: PromptPreset?
    let onSave: (String, String, String) -> Void

    @State private var name: String
    @State private var subtitle: String
    @State private var prefixText: String

    init(existing: PromptPreset?, onSave: @escaping (String, String, String) -> Void) {
        self.existing = existing
        self.onSave = onSave
        _name = State(initialValue: existing?.name ?? "")
        _subtitle = State(initialValue: existing?.localizedSubtitle ?? "")
        _prefixText = State(initialValue: existing?.prefixText ?? """
        Spoken: um hey can you send the slides tomorrow no wait Friday morning
        Clean: Can you send the slides on Friday morning?

        """)
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("Preset Info") {
                    TextField("Name (e.g. Email Polish)", text: $name)
                    TextField("Subtitle (optional)", text: $subtitle)
                }

                Section {
                    TextEditor(text: $prefixText)
                        .font(.footnote.monospaced())
                        .frame(minHeight: 160)
                } header: {
                    Text("Few-Shot Prefix")
                } footer: {
                    Text("End with a newline. The app appends `Spoken: {transcript}\\nClean:` automatically for prefix caching.")
                }
            }
            .navigationTitle(existing == nil ? "New Preset" : "Edit Preset")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        onSave(name, subtitle, prefixText)
                        dismiss()
                    }
                    .fontWeight(.semibold)
                    .disabled(
                        name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            || prefixText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    )
                }
            }
        }
    }
}
