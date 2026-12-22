import LocalTypelessIPC
import SwiftUI

struct HistoryView: View {
    @EnvironmentObject private var coordinator: AppCoordinator
    @Environment(\.dismiss) private var dismiss

    @State private var searchText = ""
    @State private var showRaw = false

    private var filteredItems: [DictationHistoryItem] {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return coordinator.history }
        return coordinator.history.filter {
            $0.finalText.localizedCaseInsensitiveContains(query)
                || $0.rawText.localizedCaseInsensitiveContains(query)
                || $0.language.localizedCaseInsensitiveContains(query)
        }
    }

    var body: some View {
        NavigationStack {
            Group {
                if filteredItems.isEmpty {
                    ContentUnavailableView(
                        coordinator.history.isEmpty ? "No Dictations Yet" : "No Matches",
                        systemImage: coordinator.history.isEmpty ? "waveform" : "magnifyingglass",
                        description: Text(coordinator.history.isEmpty ? "Your on-device transcripts will appear here." : "Try a different search term.")
                    )
                } else {
                    List {
                        Section {
                            Toggle("Show Raw Transcript", isOn: $showRaw)
                                .font(.subheadline)
                        }

                        Section {
                            ForEach(filteredItems) { item in
                                VStack(alignment: .leading, spacing: 8) {
                                    Text(item.finalText)
                                        .font(.body)
                                        .textSelection(.enabled)

                                    if showRaw && !item.rawText.isEmpty && item.rawText != item.finalText {
                                        Text("Raw: \(item.rawText)")
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }

                                    HStack(spacing: 6) {
                                        Text(item.createdAt, format: .dateTime.month().day().hour().minute())
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)

                                        if item.asrMs > 0 {
                                            MetricBadge(label: "ASR", value: "\(item.asrMs)ms", tint: LTTheme.cyan)
                                        }
                                        if item.tidyMs > 0 {
                                            MetricBadge(label: "Tidy", value: "\(item.tidyMs)ms", tint: LTTheme.violet)
                                        }

                                        Spacer()

                                        Button {
                                            coordinator.copyText(item.finalText)
                                        } label: {
                                            Image(systemName: "doc.on.doc")
                                                .font(.caption)
                                        }
                                        .buttonStyle(.borderless)

                                        ShareLink(item: item.finalText) {
                                            Image(systemName: "square.and.arrow.up")
                                                .font(.caption)
                                        }
                                        .buttonStyle(.borderless)
                                    }
                                }
                                .padding(.vertical, 4)
                                .swipeActions(edge: .trailing) {
                                    Button(role: .destructive) {
                                        coordinator.deleteHistoryItem(item)
                                    } label: {
                                        Label("Delete", systemImage: "trash")
                                    }
                                }
                            }
                        }
                    }
                    .listStyle(.insetGrouped)
                }
            }
            .navigationTitle("History")
            .searchable(text: $searchText, prompt: "Search transcripts")
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    if !coordinator.history.isEmpty {
                        Button("Clear", role: .destructive) {
                            coordinator.clearHistory()
                        }
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .fontWeight(.semibold)
                }
            }
        }
    }
}
