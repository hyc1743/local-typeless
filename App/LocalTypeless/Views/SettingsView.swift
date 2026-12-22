import LocalTypelessIPC
import SwiftUI
import UIKit

struct SettingsView: View {
    @EnvironmentObject private var coordinator: AppCoordinator

    @State private var newHotword = ""
    @State private var showNewPresetSheet = false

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
            .sheet(isPresented: $showNewPresetSheet) {
                CustomPresetEditorSheet { name, subtitle, prefix in
                    coordinator.addCustomPreset(name: name, subtitle: subtitle, prefixText: prefix)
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
                set: { val in coordinator.updateSettings { $0.asrOnlyMode = val } }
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
            Text("Full ANE uses ~2.4–2.6 GB RAM. Enable ASR-Only Mode (~1.8 GB) on 8 GB devices or when free RAM is tight. Warm sessions keep a silent audio loop so the keyboard stays in-app without switching.")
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

            ForEach(coordinator.settings.hotwords, id: \.self) { word in
                Text(word)
            }
            .onDelete { offsets in
                coordinator.updateSettings { $0.hotwords.remove(atOffsets: offsets) }
            }
        } header: {
            Text("Hotwords & Custom Terms")
        } footer: {
            Text("Hint rare names, brands, or technical terms to guide cleanup.")
        }
    }

    // MARK: - Custom Prompt Presets

    private var customPresetsSection: some View {
        Section {
            ForEach(coordinator.settings.customPrompts) { preset in
                VStack(alignment: .leading, spacing: 3) {
                    Text(preset.name)
                        .font(.subheadline.weight(.semibold))
                    if !preset.localizedSubtitle.isEmpty {
                        Text(preset.localizedSubtitle)
                            .font(.caption)
                            .foregroundStyle(.secondary)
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
            Text("Qwen3.5-0.8B-Base uses few-shot completion format (`Spoken: ...\\nClean: ...`).")
        }
    }

    // MARK: - Signing & Diagnostics

    private var diagnosticsSection: some View {
        let status = coordinator.appGroupStatus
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
                Text(coordinator.pipeline.memoryAvailableMB > 0 ? "\(coordinator.pipeline.memoryAvailableMB) MB" : "—")
                    .font(.caption.monospacedDigit().weight(.medium))
            }

            LabeledContent("Live Activities") {
                Text(LiveActivityManager.shared.isSupported ? "Enabled" : "Disabled / Stripped")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(LiveActivityManager.shared.isSupported ? LTTheme.emerald : .secondary)
            }

            Button {
                coordinator.refreshStorageState()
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
        Section("Keyboard Setup Checklist") {
            checklistRow(step: 1, title: "Download Qwen3-ASR-1.7B", done: coordinator.isASRInstalled)
            checklistRow(step: 2, title: "Add Local Typeless Keyboard", done: false)
            checklistRow(step: 3, title: "Enable \"Allow Full Access\"", done: coordinator.appGroupStatus.isAvailable)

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
        }
    }

    private func checklistRow(step: Int, title: String, done: Bool) -> some View {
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
            Text(title)
                .font(.subheadline)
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

private struct CustomPresetEditorSheet: View {
    @Environment(\.dismiss) private var dismiss
    let onSave: (String, String, String) -> Void

    @State private var name = ""
    @State private var subtitle = ""
    @State private var prefixText = """
    Spoken: um hey can you send the slides tomorrow no wait Friday morning
    Clean: Can you send the slides on Friday morning?

    """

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
            .navigationTitle("New Preset")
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
                    .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || prefixText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
        }
    }
}
