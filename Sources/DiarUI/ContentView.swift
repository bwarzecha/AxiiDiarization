// Main view for DiarUI: toolbar, timeline, transcript, speaker panel with synchronized scrolling.

import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @State private var viewModel = DiarUIViewModel()
    @State private var editingSpeaker: String?
    @State private var editingName = ""

    private let speakerColors: [Color] = [
        .blue, .green, .orange, .purple, .red, .cyan, .pink, .yellow, .mint, .indigo,
    ]

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            Divider()
            timelineSection
            Divider()
            HSplitView {
                transcriptPanel
                    .frame(minWidth: 350)
                speakerPanel
                    .frame(minWidth: 220, maxWidth: 280)
            }
        }
        .onAppear { viewModel.loadModels() }
    }

    // MARK: - Toolbar

    private var toolbar: some View {
        HStack(spacing: 12) {
            Button("Load") {
                let panel = NSOpenPanel()
                panel.allowedContentTypes = [.audio]
                panel.canChooseDirectories = false
                if panel.runModal() == .OK, let url = panel.url {
                    viewModel.loadAudio(url: url)
                }
            }
            .disabled(!viewModel.isModelLoaded)

            Button("Start") { viewModel.startStreaming() }
                .disabled(!viewModel.audioLoaded || viewModel.isProcessing || viewModel.isTranscribing)

            Button("Stop") { viewModel.stopStreaming() }
                .disabled(!viewModel.isProcessing)

            Button(viewModel.isPlaying ? "Pause" : "Play") { viewModel.togglePlayback() }
                .disabled(!viewModel.audioLoaded)

            Spacer()

            Text(viewModel.statusMessage)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    // MARK: - Timeline + Slider

    private var timelineSection: some View {
        VStack(spacing: 4) {
            TimelineView(
                segments: viewModel.segments,
                duration: viewModel.duration,
                currentTime: viewModel.audio.currentTime,
                onSeek: { viewModel.seek(to: $0) }
            )
            .padding(.horizontal, 8)

            HStack {
                Slider(
                    value: Binding(
                        get: { viewModel.audio.currentTime },
                        set: { viewModel.seek(to: $0) }
                    ),
                    in: 0...max(viewModel.duration, 0.01)
                )

                Text(formatTime(viewModel.audio.currentTime) + " / " + formatTime(viewModel.duration))
                    .monospacedDigit()
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(width: 100, alignment: .trailing)
            }
            .padding(.horizontal, 12)
            .padding(.bottom, 4)
        }
    }

    // MARK: - Transcript Panel

    private var transcriptPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Transcript")
                    .font(.headline)
                Spacer()
                if viewModel.isTranscribing {
                    ProgressView()
                        .scaleEffect(0.6)
                }
                Text("\(viewModel.transcriptLines.count) lines")
                    .foregroundStyle(.secondary)
                    .font(.caption)
            }
            .padding(.horizontal, 8)
            .padding(.top, 8)

            if viewModel.transcriptLines.isEmpty {
                Spacer()
                Text(viewModel.isTranscribing ? "Transcribing..." : "Run diarization to see transcript")
                    .foregroundStyle(.tertiary)
                    .frame(maxWidth: .infinity)
                Spacer()
            } else {
                ScrollViewReader { proxy in
                    List(viewModel.transcriptLines) { line in
                        let isActive = line.id == viewModel.activeLineID
                        HStack(alignment: .top, spacing: 8) {
                            Text(formatTime(line.start))
                                .font(.caption)
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                                .frame(width: 45, alignment: .trailing)

                            Circle()
                                .fill(speakerColors[line.colorIndex % speakerColors.count])
                                .frame(width: 8, height: 8)
                                .padding(.top, 4)

                            VStack(alignment: .leading, spacing: 2) {
                                Text(line.displayName)
                                    .font(.caption)
                                    .fontWeight(.semibold)
                                    .foregroundColor(speakerColors[line.colorIndex % speakerColors.count])
                                Text(line.text)
                                    .font(.body)
                            }
                        }
                        .padding(.vertical, 2)
                        .padding(.horizontal, 4)
                        .background(
                            RoundedRectangle(cornerRadius: 4)
                                .fill(isActive ? Color.accentColor.opacity(0.15) : .clear)
                        )
                        .id(line.id)
                        .contentShape(Rectangle())
                        .onTapGesture { viewModel.seek(to: line.start) }
                    }
                    .onChange(of: viewModel.activeLineID) { _, newID in
                        if let id = newID {
                            withAnimation(.easeInOut(duration: 0.2)) {
                                proxy.scrollTo(id, anchor: .center)
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Speaker Panel

    private var speakerPanel: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Speakers")
                .font(.headline)
                .padding(.top, 8)

            Text("\(viewModel.speakerCount) detected, \(viewModel.matchedCount) matched")
                .foregroundStyle(.secondary)
                .font(.caption)

            Divider()

            if viewModel.speakerCount == 0 {
                Text("Run diarization to see speakers")
                    .foregroundStyle(.tertiary)
                    .font(.caption)
            } else {
                let labels = uniqueSpeakerLabels()
                ForEach(labels, id: \.self) { label in
                    speakerRow(label: label)
                }
            }

            Spacer()

            if !viewModel.speakerNames.isEmpty {
                Divider()
                Text("Profiles")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                ForEach(Array(viewModel.speakerNames.keys.sorted()), id: \.self) { label in
                    if let name = viewModel.speakerNames[label] {
                        Text("\(label) = \(name)")
                            .font(.caption)
                    }
                }
            }
        }
        .padding(.horizontal, 8)
    }

    private func speakerRow(label: String) -> some View {
        let isActive = viewModel.activeSpeaker == label
        let idx = speakerIndex(label)

        return HStack {
            Circle()
                .fill(speakerColors[idx % speakerColors.count])
                .frame(width: 10, height: 10)

            if editingSpeaker == label {
                TextField("Name", text: $editingName, onCommit: {
                    if !editingName.isEmpty {
                        viewModel.assignName(speakerLabel: label, name: editingName)
                    }
                    editingSpeaker = nil
                })
                .textFieldStyle(.roundedBorder)
                .frame(width: 120)
            } else {
                let displayName = viewModel.speakerNames[label] ?? label
                Text(displayName)
                    .fontWeight(isActive ? .bold : .medium)
            }

            Spacer()

            Button("Rename") {
                editingName = viewModel.speakerNames[label] ?? ""
                editingSpeaker = label
            }
            .buttonStyle(.borderless)
            .font(.caption)
        }
        .padding(.vertical, 2)
        .padding(.horizontal, 4)
        .background(
            RoundedRectangle(cornerRadius: 4)
                .fill(isActive ? Color.accentColor.opacity(0.1) : .clear)
        )
    }

    // MARK: - Helpers

    private func uniqueSpeakerLabels() -> [String] {
        let labels = Set(viewModel.segments.map { $0.speakerLabel })
        return labels.sorted()
    }

    private func speakerIndex(_ label: String) -> Int {
        uniqueSpeakerLabels().firstIndex(of: label) ?? 0
    }

    private func formatTime(_ seconds: Double) -> String {
        let mins = Int(seconds) / 60
        let secs = Int(seconds) % 60
        return String(format: "%d:%02d", mins, secs)
    }
}
