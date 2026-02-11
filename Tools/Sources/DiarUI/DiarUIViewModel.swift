// ViewModel for DiarUI: pipeline, streaming, FluidAudio transcription, playback sync.

import SwiftUI
import AxiiDiarization
import FluidAudio
import Foundation

// Disambiguate types shared between AxiiDiarization and FluidAudio
private typealias DiarResult = AxiiDiarization.DiarizationResult
private typealias DiarSegment = AxiiDiarization.DiarizationSegment

// MARK: - Display Types

struct DisplaySegment: Identifiable {
    let id = UUID()
    let start: Double
    let end: Double
    let speakerLabel: String
    var displayName: String
    let colorIndex: Int
}

struct TranscriptLine: Identifiable {
    let id = UUID()
    let start: Double
    let end: Double
    let speakerLabel: String
    var displayName: String
    let text: String
    let colorIndex: Int
}

struct UIProfile: SpeakerProfile, Codable, Sendable {
    var name: String
    var embeddings: [[Float]]
}

// MARK: - ViewModel

@MainActor
@Observable
final class DiarUIViewModel {
    // State
    var segments = [DisplaySegment]()
    var transcriptLines = [TranscriptLine]()
    var speakerCount = 0
    var matchedCount = 0
    var statusMessage = "Loading models..."
    var isProcessing = false
    var isModelLoaded = false
    var isTranscribing = false
    var audioLoaded = false
    var speakerNames = [String: String]()

    // Sync: single source of truth for playhead position
    var currentTime: Double {
        get { audio.currentTime }
        set { audio.seek(to: newValue) }
    }
    var duration: Double { audio.duration }
    var isPlaying: Bool { audio.isPlaying }

    let audio = AudioService()

    private var pipeline: DiarizationPipeline?
    private var session: DiarizationSession?
    private var audioSamples = [Float]()
    private var feedOffset = 0
    private var streamTimer: Timer?
    private var profiles = [UIProfile]()
    private var lastResult: DiarResult?
    private var asrManager: AsrManager?

    private let chunkDuration = 15.0

    private let profilesPath: String = {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            .appendingPathComponent("DiarUI", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("profiles.json").path
    }()

    // MARK: - Computed

    var activeLineID: UUID? {
        transcriptLines.first(where: { currentTime >= $0.start && currentTime < $0.end })?.id
            ?? transcriptLines.last(where: { currentTime >= $0.start })?.id
    }

    var activeSpeaker: String? {
        segments.first(where: { currentTime >= $0.start && currentTime < $0.end })?.speakerLabel
    }

    /// Find Models/ directory by walking up from the executable path.
    private static func findModelsDir() -> String? {
        let fm = FileManager.default
        let marker = "Models/sortformer_4spk_v21.mlpackage"

        // Check current working directory first
        if fm.fileExists(atPath: marker) { return "Models" }

        // Walk up from executable location
        var dir = URL(fileURLWithPath: CommandLine.arguments[0])
            .deletingLastPathComponent()
        for _ in 0..<10 {
            let candidate = dir.appendingPathComponent(marker)
            if fm.fileExists(atPath: candidate.path) {
                return dir.appendingPathComponent("Models").path
            }
            dir = dir.deletingLastPathComponent()
        }
        return nil
    }

    // MARK: - Model Loading

    func loadModels() {
        guard !isModelLoaded else { return }
        statusMessage = "Loading diarization models..."

        Task {
            do {
                guard let modelsDir = Self.findModelsDir() else {
                    self.statusMessage = "Models/ directory not found. Run from project root."
                    return
                }
                let p = try DiarizationPipeline(
                    sortformerModelPath: "\(modelsDir)/sortformer_4spk_v21.mlpackage",
                    embModelPath: "\(modelsDir)/wespeaker_resnet34.mlpackage",
                    windowDuration: 15.0
                )
                self.pipeline = p
                self.loadProfiles()
                self.statusMessage = "Loading transcription model..."

                // Load FluidAudio Parakeet
                let models = try await AsrModels.downloadAndLoad(version: .v3)
                let manager = AsrManager(config: .default)
                try await manager.initialize(models: models)
                self.asrManager = manager

                self.isModelLoaded = true
                self.statusMessage = "Models loaded. Load an audio file."
            } catch {
                self.statusMessage = "Model load failed: \(error.localizedDescription)"
            }
        }
    }

    // MARK: - Audio Loading

    func loadAudio(url: URL) {
        statusMessage = "Loading audio..."
        Task {
            do {
                let samples = try audio.loadAudio(url: url)
                self.audioSamples = samples
                self.audioLoaded = true
                self.feedOffset = 0
                self.segments = []
                self.transcriptLines = []
                self.speakerCount = 0
                self.matchedCount = 0
                self.lastResult = nil
                self.statusMessage = String(format: "Audio loaded: %.1fs. Press Start.", audio.duration)
            } catch {
                self.statusMessage = "Audio load failed: \(error.localizedDescription)"
            }
        }
    }

    // MARK: - Streaming Diarization

    func startStreaming() {
        guard let pipeline, audioLoaded, !isProcessing else { return }
        session = pipeline.createSession()
        feedOffset = 0
        segments = []
        transcriptLines = []
        isProcessing = true
        statusMessage = "Streaming..."
        feedNextChunk()
    }

    func stopStreaming() {
        streamTimer?.invalidate()
        streamTimer = nil
        isProcessing = false
        statusMessage = "Stopped"
    }

    private func feedNextChunk() {
        guard let session else { return }

        let chunkSamples = Int(chunkDuration * 16000.0)
        let end = min(feedOffset + chunkSamples, audioSamples.count)
        let chunk = Array(audioSamples[feedOffset..<end])
        feedOffset = end

        session.addAudio(chunk)
        let processed = Double(feedOffset) / 16000.0
        let totalDuration = audio.duration
        let isDone = feedOffset >= audioSamples.count
        statusMessage = String(format: "Diarizing %.1fs / %.1fs...", processed, totalDuration)

        // Run heavy processing off main thread to keep UI responsive
        Task.detached {
            let result = session.process()
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.lastResult = result
                self.updateDisplaySegments()

                if isDone {
                    self.isProcessing = false
                    self.statusMessage = String(
                        format: "Diarization done. %d segments, %d speakers. Transcribing...",
                        result.segments.count, result.speakers.count
                    )
                    self.runTranscription()
                } else {
                    self.streamTimer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: false) { [weak self] _ in
                        Task { @MainActor in
                            self?.feedNextChunk()
                        }
                    }
                }
            }
        }
    }

    // MARK: - Transcription

    private func runTranscription() {
        guard let result = lastResult, let asrManager else {
            statusMessage = "Transcription model not available"
            return
        }

        isTranscribing = true

        Task {
            var lines = [TranscriptLine]()
            let speakerLabels = result.speakers.map { $0.label }.sorted()
            let labelToIndex = Dictionary(uniqueKeysWithValues: speakerLabels.enumerated().map { ($1, $0) })

            // Group consecutive same-speaker segments for natural transcript lines
            let grouped = groupConsecutiveSegments(result.segments)

            for (idx, group) in grouped.enumerated() {
                let start = group.first!.start
                let end = group.last!.end
                let speaker = group.first!.speaker
                let durationSec = end - start

                statusMessage = String(
                    format: "Transcribing %d/%d (%.1fs - %.1fs)...",
                    idx + 1, grouped.count, start, end
                )

                // Skip very short segments (FluidAudio needs >0.5s)
                guard durationSec >= 0.5 else { continue }

                // Extract audio slice
                let startSample = Int(start * 16000.0)
                let endSample = min(Int(end * 16000.0), audioSamples.count)
                guard startSample < endSample else { continue }
                let slice = Array(audioSamples[startSample..<endSample])

                do {
                    let asrResult = try await asrManager.transcribe(slice, source: .microphone)
                    let text = asrResult.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !text.isEmpty else { continue }

                    let nameMap = buildNameMap(result: result)
                    let displayName = nameMap[speaker.label] ?? speaker.label
                    let colorIndex = labelToIndex[speaker.label] ?? 0

                    lines.append(TranscriptLine(
                        start: start, end: end,
                        speakerLabel: speaker.label,
                        displayName: displayName,
                        text: text,
                        colorIndex: colorIndex
                    ))
                } catch {
                    // Skip segments that fail to transcribe
                }
            }

            self.transcriptLines = lines
            self.isTranscribing = false
            self.statusMessage = String(
                format: "Done. %d segments, %d speakers, %d transcript lines.",
                result.segments.count, result.speakers.count, lines.count
            )
        }
    }

    /// Group consecutive segments with the same speaker into arrays.
    private func groupConsecutiveSegments(_ segments: [DiarSegment]) -> [[DiarSegment]] {
        guard !segments.isEmpty else { return [] }
        var groups = [[DiarSegment]]()
        var current = [segments[0]]
        for seg in segments.dropFirst() {
            if seg.speaker.label == current.last!.speaker.label {
                current.append(seg)
            } else {
                groups.append(current)
                current = [seg]
            }
        }
        groups.append(current)
        return groups
    }

    // MARK: - Playback

    func togglePlayback() {
        audio.togglePlayback()
    }

    func seek(to time: Double) {
        audio.seek(to: time)
    }

    // MARK: - Speaker Assignment

    func assignName(speakerLabel: String, name: String) {
        speakerNames[speakerLabel] = name

        if let result = lastResult,
           let speaker = result.speakers.first(where: { $0.label == speakerLabel }) {
            if let idx = profiles.firstIndex(where: { $0.name == name }) {
                profiles[idx].embeddings.append(speaker.embedding)
            } else {
                profiles.append(UIProfile(name: name, embeddings: [speaker.embedding]))
            }
            saveProfiles()
            updateDisplaySegments()
            updateTranscriptNames()
        }
    }

    // MARK: - Private Helpers

    private func buildNameMap(result: DiarResult) -> [String: String] {
        let matches = SpeakerMatcher.match(speakers: result.speakers, against: profiles)
        var nameMap = [String: String]()
        for match in matches {
            if let profile = match.profile {
                nameMap[match.speaker.label] = profile.name
            }
        }
        for (label, name) in speakerNames {
            nameMap[label] = name
        }
        return nameMap
    }

    private func updateDisplaySegments() {
        guard let result = lastResult else { return }

        let nameMap = buildNameMap(result: result)
        let speakerLabels = result.speakers.map { $0.label }.sorted()
        let labelToIndex = Dictionary(uniqueKeysWithValues: speakerLabels.enumerated().map { ($1, $0) })

        segments = result.segments.map { seg in
            let idx = labelToIndex[seg.speaker.label] ?? 0
            let displayName = nameMap[seg.speaker.label] ?? seg.speaker.label
            return DisplaySegment(
                start: seg.start, end: seg.end,
                speakerLabel: seg.speaker.label,
                displayName: displayName,
                colorIndex: idx
            )
        }
        speakerCount = result.speakers.count
        matchedCount = SpeakerMatcher.match(speakers: result.speakers, against: profiles)
            .filter { $0.profile != nil }.count
    }

    private func updateTranscriptNames() {
        guard let result = lastResult else { return }
        let nameMap = buildNameMap(result: result)
        transcriptLines = transcriptLines.map { line in
            var updated = line
            updated.displayName = nameMap[line.speakerLabel] ?? line.speakerLabel
            return updated
        }
    }

    // MARK: - Profile Persistence

    private func loadProfiles() {
        guard FileManager.default.fileExists(atPath: profilesPath),
              let data = try? Data(contentsOf: URL(fileURLWithPath: profilesPath)),
              let loaded = try? JSONDecoder().decode([UIProfile].self, from: data) else { return }
        profiles = loaded
    }

    private func saveProfiles() {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .prettyPrinted
        guard let data = try? encoder.encode(profiles) else { return }
        try? data.write(to: URL(fileURLWithPath: profilesPath))
    }
}
