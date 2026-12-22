import LocalTypelessEngine
import LocalTypelessIPC
import SwiftUI

struct ModelsView: View {
    @EnvironmentObject private var coordinator: AppCoordinator
    @State private var customMirrorURL = ""
    @State private var showCustomMirror = false
    @State private var pendingDeleteKind: ModelKind?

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
                    Text(formatBytes(coordinator.availableDiskBytes) + " Available")
                        .font(.subheadline.weight(.semibold))
                    Text(
                        coordinator.diskSpaceIsLow
                            ? "Keep ≥15 GB free so iOS does not evict the Core AI ANE compile cache."
                            : "Combined models: ~3.00 GiB + on-device ANE cache."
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

                            Text(formatBytes(spec.totalBytes))
                                .font(.caption2.monospacedDigit().weight(.medium))
                                .foregroundStyle(.secondary)
                        }
                    }

                    Spacer()

                    statusIcon(installed: installed, downloading: downloading, hasError: progress?.errorMessage != nil)
                }

                if let progress, downloading || progress.isVerifying || progress.errorMessage != nil {
                    VStack(alignment: .leading, spacing: 6) {
                        let fraction = progress.totalBytes > 0
                            ? min(1.0, Double(progress.completedBytes) / Double(progress.totalBytes))
                            : 0.0

                        ProgressView(value: fraction)
                            .tint(progress.errorMessage != nil ? LTTheme.coral : roleColor)

                        HStack {
                            if let err = progress.errorMessage {
                                Text(err)
                                    .font(.caption2)
                                    .foregroundStyle(LTTheme.coral)
                                    .lineLimit(2)
                            } else if progress.isVerifying {
                                Text("Verifying SHA-256 checksums...")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            } else {
                                Text("\(progress.fileName) · \(progress.completedFiles)/\(progress.totalFiles)")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                            Spacer()
                            if progress.bytesPerSecond > 0 && downloading {
                                Text(formatBytes(Int64(progress.bytesPerSecond)) + "/s")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }

                        if downloading {
                            Text("\(formatBytes(progress.completedBytes)) / \(formatBytes(progress.totalBytes))")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                } else if installed {
                    HStack {
                        Label("Installed (\(formatBytes(installedSize)))", systemImage: "checkmark.circle.fill")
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
                            coordinator.startDownload(kind)
                        } label: {
                            Label(
                                progress?.errorMessage != nil ? "Retry Download" : "Download",
                                systemImage: "arrow.down.circle.fill"
                            )
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(roleColor)
                    }
                }
            }
            .padding(.vertical, 4)
        } footer: {
            if kind == .asr {
                Text("2.14 GiB · Up to ~18s single clip KV cache · Auto-language + top-K alternatives.")
            } else {
                Text("0.86 GiB · Spoken filler removal, self-correction & punctuation cleanup on ANE (59–103ms).")
            }
        }
    }

    @ViewBuilder
    private func statusIcon(installed: Bool, downloading: Bool, hasError: Bool) -> some View {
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
        } else {
            Image(systemName: "icloud.and.arrow.down")
                .font(.title3)
                .foregroundStyle(.secondary)
        }
    }

    // MARK: - Download Source

    private var downloadSourceSection: some View {
        Section("Download Source") {
            sourceRow(title: "Hugging Face", subtitle: "huggingface.co", url: SharedConstants.huggingFaceBaseURL)
            sourceRow(title: "HF Mirror (China)", subtitle: "hf-mirror.com", url: SharedConstants.huggingFaceMirrorBaseURL)

            Toggle("Custom Mirror URL", isOn: $showCustomMirror)
                .font(.subheadline)
                .onChange(of: showCustomMirror) { _, enabled in
                    if !enabled {
                        coordinator.updateSettings { $0.hfMirrorBaseURL = SharedConstants.huggingFaceBaseURL }
                    }
                }

            if showCustomMirror {
                HStack {
                    TextField("https://mirror.example.com", text: $customMirrorURL)
                        .keyboardType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .font(.footnote.monospaced())
                    Button("Apply") {
                        let trimmed = customMirrorURL.trimmingCharacters(in: .whitespacesAndNewlines)
                        if trimmed.hasPrefix("http") {
                            coordinator.updateSettings { $0.hfMirrorBaseURL = trimmed }
                        }
                    }
                    .font(.caption.weight(.semibold))
                }
            }
        }
    }

    private func sourceRow(title: String, subtitle: String, url: String) -> some View {
        let selected = !showCustomMirror && coordinator.settings.hfMirrorBaseURL == url
        return Button {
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

    private func formatBytes(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.allowedUnits = [.useGB, .useMB]
        formatter.countStyle = .binary
        return formatter.string(fromByteCount: max(0, bytes))
    }
}
