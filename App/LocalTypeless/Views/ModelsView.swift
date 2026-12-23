import LocalTypelessEngine
import LocalTypelessIPC
import SwiftUI

struct ModelsView: View {
    @EnvironmentObject private var coordinator: AppCoordinator
    @State private var customMirrorURL = ""
    @State private var showCustomMirror = false
    @State private var mirrorValidationError: String?
    @State private var lastStandardMirrorURL: String = SharedConstants.huggingFaceBaseURL
    @State private var expandedErrorKinds: Set<ModelKind> = []
    @State private var pendingDeleteKind: ModelKind?

    private static let byteFormatter: ByteCountFormatter = {
        let formatter = ByteCountFormatter()
        formatter.allowedUnits = [.useGB, .useMB]
        formatter.countStyle = .decimal
        return formatter
    }()

    var body: some View {
        NavigationStack {
            List {
                storageHeaderSection

                modelSection(for: .asr)
                modelSection(for: .tidy)

                downloadSourceSection

                maintenanceSection
            }
            .listStyle(.insetGrouped)
            .navigationTitle("Models")
            .onAppear {
                coordinator.refreshStorageState()
                let base = coordinator.settings.hfMirrorBaseURL
                if base != SharedConstants.huggingFaceBaseURL && base != SharedConstants.huggingFaceMirrorBaseURL {
                    showCustomMirror = true
                    customMirrorURL = base
                } else {
                    lastStandardMirrorURL = base
                }
            }
            .confirmationDialog(
                "Delete Model?",
                isPresented: Binding(
                    get: { pendingDeleteKind != nil },
                    set: { if !$0 { pendingDeleteKind = nil } }
                ),
                titleVisibility: .visible
            ) {
                if let kind = pendingDeleteKind {
                    Button("Delete \(kind == .asr ? "Qwen3-ASR-1.7B" : "Qwen3.5-0.8B")", role: .destructive) {
                        coordinator.deleteModel(kind)
                        pendingDeleteKind = nil
                    }
                }
                Button("Cancel", role: .cancel) { pendingDeleteKind = nil }
            } message: {
                Text("You can re-download the model anytime. Core AI cache can be cleared separately.")
            }
        }
    }

    // MARK: - Storage & Compile Notice

    private var storageHeaderSection: some View {
        Section {
            HStack(spacing: 14) {
                ZStack {
                    Circle()
                        .fill((coordinator.diskSpaceIsLow ? LTTheme.amber : LTTheme.emerald).opacity(0.16))
                        .frame(width: 42, height: 42)
                    Image(systemName: coordinator.diskSpaceIsLow ? "exclamationmark.triangle.fill" : "internaldrive.fill")
                        .foregroundStyle(coordinator.diskSpaceIsLow ? LTTheme.amber : LTTheme.emerald)
                }

                VStack(alignment: .leading, spacing: 3) {
                    Text(Self.formatBytes(coordinator.availableDiskBytes) + " Available")
                        .font(.subheadline.weight(.semibold))
                    Text(
                        coordinator.diskSpaceIsLow
                            ? "Keep ≥15 GB free so iOS does not evict the Core AI ANE compile cache."
                            : "Combined models: ~3.22 GB + on-device ANE cache."
                    )
                    .font(.caption)
                    .foregroundStyle(coordinator.diskSpaceIsLow ? LTTheme.amber : .secondary)
                }
            }
            .padding(.vertical, 2)

            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "clock.badge.exclamationmark")
                    .font(.caption)
                    .foregroundStyle(LTTheme.indigo)
                    .padding(.top, 2)
                Text("First launch AOT compiles graphs onto the Neural Engine (~31s for ASR + ~88s for Tidy). Subsequent warm loads take <0.4s.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    // MARK: - Model Card Section

    private func modelSection(for kind: ModelKind) -> some View {
        let spec = ModelManifest.spec(for: kind)
        let installed = coordinator.installedModels.contains(kind)
        let downloading = coordinator.isDownloading(kind)
        let paused = coordinator.isDownloadPaused(kind)
        let progress = coordinator.downloadProgress[kind]
        let installedSize = coordinator.installedBytes[kind] ?? 0
        let roleBadge = kind == .asr ? "Required · Speech Recognition" : "Optional · Spoken Cleanup"
        let roleColor = kind == .asr ? LTTheme.cyan : LTTheme.violet

        return Section {
            VStack(alignment: .leading, spacing: 12) {
                HStack(alignment: .top) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(spec.displayName)
                            .font(.headline)
                        Text(spec.repoID)
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        HStack(spacing: 6) {
                            Text(roleBadge)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(roleColor)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(roleColor.opacity(0.13), in: Capsule())

                            Text(Self.formatBytes(spec.totalBytes))
                                .font(.caption2.monospacedDigit().weight(.medium))
                                .foregroundStyle(.secondary)
                        }
                    }

                    Spacer()

                    statusIcon(
                        installed: installed,
                        downloading: downloading,
                        paused: paused,
                        hasError: progress?.errorMessage != nil
                    )
                }

                if let progress, downloading || paused || progress.isVerifying || progress.errorMessage != nil {
                    VStack(alignment: .leading, spacing: 6) {
                        let fraction = progress.totalBytes > 0
                            ? min(1.0, Double(progress.completedBytes) / Double(progress.totalBytes))
                            : 0.0

                        ProgressView(value: fraction)
                            .tint(
                                progress.errorMessage != nil
                                    ? LTTheme.coral
                                    : (paused ? LTTheme.amber : roleColor)
                            )

                        if let err = progress.errorMessage {
                            let isExpanded = expandedErrorKinds.contains(kind)
                            VStack(alignment: .leading, spacing: 6) {
                                Text(err)
                                    .font(.caption2)
                                    .foregroundStyle(LTTheme.coral)
                                    .lineLimit(isExpanded ? nil : 3)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)

                                HStack(spacing: 12) {
                                    Button(isExpanded ? "Show Less" : "Expand") {
                                        if isExpanded {
                                            expandedErrorKinds.remove(kind)
                                        } else {
                                            expandedErrorKinds.insert(kind)
                                        }
                                    }
                                    .font(.caption2.weight(.semibold))
                                    .buttonStyle(.borderless)

                                    Button {
                                        coordinator.copyText(err, label: "Error copied")
                                    } label: {
                                        Label("Copy", systemImage: "doc.on.doc")
                                            .font(.caption2.weight(.semibold))
                                    }
                                    .buttonStyle(.borderless)
                                }
                            }
                            .padding(8)
                            .background(LTTheme.coral.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
                            .contentShape(Rectangle())
                            .onTapGesture {
                                if isExpanded {
                                    expandedErrorKinds.remove(kind)
                                } else {
                                    expandedErrorKinds.insert(kind)
                                }
                            }
                        } else if progress.isVerifying {
                            HStack(spacing: 6) {
                                ProgressView()
                                    .controlSize(.small)
                                Text("Verifying SHA-256…")
                                    .font(.caption2.weight(.medium))
                                    .foregroundStyle(.secondary)
                            }
                        } else {
                            HStack {
                                if paused {
                                    Text("Paused · \(progress.completedFiles)/\(progress.totalFiles)")
                                        .font(.caption2.weight(.medium))
                                        .foregroundStyle(LTTheme.amber)
                                        .lineLimit(1)
                                } else {
                                    Text("\(progress.fileName) · \(progress.completedFiles)/\(progress.totalFiles)")
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                                Spacer()
                                if progress.bytesPerSecond > 0 && downloading {
                                    Text(Self.formatBytes(Int64(progress.bytesPerSecond)) + "/s")
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }

                        if downloading || paused {
                            Text("\(Self.formatBytes(progress.completedBytes)) / \(Self.formatBytes(progress.totalBytes))")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                } else if installed {
                    HStack {
                        Label("Installed (\(Self.formatBytes(installedSize)))", systemImage: "checkmark.circle.fill")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(LTTheme.emerald)
                        Spacer()
                        Text("Apache-2.0")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }

                HStack(spacing: 10) {
                    if downloading {
                        Button {
                            coordinator.pauseDownload(kind)
                        } label: {
                            Label("Pause", systemImage: "pause.fill")
                                .font(.subheadline.weight(.semibold))
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .tint(LTTheme.amber)
                    } else if installed {
                        Button(role: .destructive) {
                            pendingDeleteKind = kind
                        } label: {
                            Label("Delete", systemImage: "trash")
                                .font(.subheadline.weight(.semibold))
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                    } else {
                        Button {
                            expandedErrorKinds.remove(kind)
                            coordinator.startDownload(kind)
                        } label: {
                            Label(
                                paused ? "Resume" : (progress?.errorMessage != nil ? "Retry Download" : "Download"),
                                systemImage: paused ? "play.fill" : "arrow.down.circle.fill"
                            )
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(paused ? LTTheme.amber : roleColor)
                    }
                }
            }
            .padding(.vertical, 4)
        } footer: {
            if kind == .asr {
                Text("2.30 GB · Up to ~18s single clip KV cache · Auto-language + top-K alternatives.")
            } else {
                Text("0.92 GB · Spoken filler removal, self-correction & punctuation cleanup on ANE (59–103ms).")
            }
        }
    }

    @ViewBuilder
    private func statusIcon(installed: Bool, downloading: Bool, paused: Bool, hasError: Bool) -> some View {
        if downloading {
            ProgressView()
        } else if installed {
            Image(systemName: "checkmark.seal.fill")
                .font(.title3)
                .foregroundStyle(LTTheme.emerald)
        } else if hasError {
            Image(systemName: "exclamationmark.circle.fill")
                .font(.title3)
                .foregroundStyle(LTTheme.coral)
        } else if paused {
            Image(systemName: "pause.circle.fill")
                .font(.title3)
                .foregroundStyle(LTTheme.amber)
        } else {
            Image(systemName: "icloud.and.arrow.down")
                .font(.title3)
                .foregroundStyle(.secondary)
        }
    }

    // MARK: - Download Source

    private var downloadSourceSection: some View {
        Section {
            sourceRow(title: "Hugging Face", subtitle: "huggingface.co", url: SharedConstants.huggingFaceBaseURL)
            sourceRow(title: "HF Mirror (China)", subtitle: "hf-mirror.com", url: SharedConstants.huggingFaceMirrorBaseURL)

            Toggle("Custom Mirror URL", isOn: $showCustomMirror)
                .font(.subheadline)
                .onChange(of: showCustomMirror) { _, enabled in
                    mirrorValidationError = nil
                    if !enabled {
                        coordinator.updateSettings { $0.hfMirrorBaseURL = lastStandardMirrorURL }
                    } else if customMirrorURL.isEmpty {
                        let base = coordinator.settings.hfMirrorBaseURL
                        if base != SharedConstants.huggingFaceBaseURL && base != SharedConstants.huggingFaceMirrorBaseURL {
                            customMirrorURL = base
                        }
                    }
                }

            if showCustomMirror {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        TextField("https://mirror.example.com", text: $customMirrorURL)
                            .keyboardType(.URL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .font(.footnote.monospaced())
                            .onChange(of: customMirrorURL) { _, _ in
                                mirrorValidationError = nil
                            }
                        Button("Apply") {
                            applyCustomMirrorURL()
                        }
                        .font(.caption.weight(.semibold))
                    }

                    if let mirrorValidationError {
                        Text(mirrorValidationError)
                            .font(.caption2)
                            .foregroundStyle(LTTheme.coral)
                    }
                }
            }
        } header: {
            Text("Download Source")
        }
    }

    private func applyCustomMirrorURL() {
        let trimmed = customMirrorURL.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let url = URL(string: trimmed),
              let scheme = url.scheme?.lowercased(),
              (scheme == "https" || scheme == "http"),
              let host = url.host,
              !host.isEmpty else {
            mirrorValidationError = "Enter a valid http:// or https:// mirror URL (prior source kept)."
            return
        }
        mirrorValidationError = nil
        customMirrorURL = trimmed
        coordinator.updateSettings { $0.hfMirrorBaseURL = trimmed }
        coordinator.showToast("Custom mirror applied")
    }

    private func sourceRow(title: String, subtitle: String, url: String) -> some View {
        let selected = !showCustomMirror && coordinator.settings.hfMirrorBaseURL == url
        return Button {
            mirrorValidationError = nil
            lastStandardMirrorURL = url
            showCustomMirror = false
            coordinator.updateSettings { $0.hfMirrorBaseURL = url }
        } label: {
            HStack {
                VStack(alignment: .leading, spacing: 1) {
                    Text(title)
                        .font(.subheadline)
                        .foregroundStyle(.primary)
                    Text(subtitle)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if selected {
                    Image(systemName: "checkmark")
                        .font(.subheadline.weight(.bold))
                        .foregroundStyle(LTTheme.indigo)
                }
            }
        }
    }

    // MARK: - Maintenance

    private var maintenanceSection: some View {
        Section {
            Button {
                coordinator.clearCoreAICache()
            } label: {
                Label("Clear Core AI Cache", systemImage: "arrow.triangle.2.circlepath")
            }

            Button(role: .destructive) {
                coordinator.unloadModels()
            } label: {
                Label("Unload Models from RAM", systemImage: "memorychip")
            }
        } header: {
            Text("Recovery & Memory")
        } footer: {
            if let message = coordinator.cacheStatusMessage {
                Text(message)
            } else {
                Text("If Core AI fails with a compile error after an iOS update, clearing the cache forces a clean recompile.")
            }
        }
    }

    private static func formatBytes(_ bytes: Int64) -> String {
        byteFormatter.string(fromByteCount: max(0, bytes))
    }
}
