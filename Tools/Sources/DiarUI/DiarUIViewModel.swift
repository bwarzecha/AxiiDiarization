// ViewModel for DiarUI: pipeline, streaming, FluidAudio transcription, playback sync.

import SwiftUI
import AxiiDiarization
import FluidAudio
import Foundation

// Disambiguate types shared between AxiiDiarization and FluidAudio
private typealias DiarResult = AxiiDiarization.DiarizationResult
private typealias DiarSegment = AxiiDiarization.DiarizationSegment

extension SpeakerIdentification {
    var speakerID: String? {
        switch self {
        case .unknown: nil
        case .autoMatched(let id, _): id
        case .pinned(let id): id
        }
    }
}

// MARK: - Display Types

enum IdentificationKind: Equatable {
    case unknown, autoMatched, pinned
}

struct DisplaySegment: Identifiable {
    let id = UUID()
    let start: Double
    let end: Double
    let speakerLabel: String
    let speakerID: String?
    var displayName: String
    let colorIndex: Int
    let identificationKind: IdentificationKind
    let confidence: Float?
    var effectiveSpeaker: String { speakerID ?? speakerLabel }
}

struct TranscriptLine: Identifiable {
    let id = UUID()
    let start: Double
    let end: Double
    let speakerLabel: String
    let speakerID: String?
    var displayName: String
    let text: String
    let colorIndex: Int
    let identificationKind: IdentificationKind
    let confidence: Float?
    var effectiveSpeaker: String { speakerID ?? speakerLabel }
}

struct UIProfile: SpeakerProfile, Codable, Sendable {
    var id: String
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
    private var transcribedRanges = Set<String>()
    private var pendingTranscriptions = [(start: Double, end: Double, speakerLabel: String, identification: SpeakerIdentification, colorIndex: Int)]()
    private var transcriptionTask: Task<Void, Never>?

    private let chunkDuration = 15.0
    private var reprocessVersion = 0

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
        segments.first(where: { currentTime >= $0.start && currentTime < $0.end })?.effectiveSpeaker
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
                self.transcribedRanges = []
                self.pendingTranscriptions = []
                self.transcriptionTask?.cancel()
                self.transcriptionTask = nil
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
        session = profiles.isEmpty
            ? pipeline.createSession()
            : pipeline.createSession(knownSpeakers: profiles)
        feedOffset = 0
        segments = []
        transcriptLines = []
        transcribedRanges = []
        pendingTranscriptions = []
        transcriptionTask?.cancel()
        transcriptionTask = nil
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
            let result = isDone ? session.finalize() : session.process()
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.lastResult = result
                self.updateDisplaySegments()
                self.transcribeNewSegments(from: result)

                if isDone {
                    self.isProcessing = false
                    self.exportEnrichedEmbeddings(from: result)
                    let diarStatus = String(
                        format: "Diarization done. %d segments, %d speakers.",
                        result.segments.count, result.speakers.count
                    )
                    if self.isTranscribing {
                        self.statusMessage = diarStatus + " Transcribing..."
                    } else {
                        self.statusMessage = diarStatus
                    }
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

    // MARK: - Transcription (runs in parallel with diarization)

    /// Enqueue new segments for transcription.
    /// Called after each process()/finalize() — segments are queued and
    /// processed serially by a single task to avoid concurrent ASR calls.
    private func transcribeNewSegments(from result: DiarResult) {
        guard asrManager != nil else { return }

        let grouped = groupConsecutiveSegments(result.segments)
        let speakerLabels = result.speakers.map { $0.label }.sorted()
        let labelToIndex = Dictionary(uniqueKeysWithValues: speakerLabels.enumerated().map { ($1, $0) })

        // Find groups whose time ranges haven't been transcribed yet
        for group in grouped {
            let start = group.first!.start
            let end = group.last!.end
            let key = String(format: "%.3f-%.3f", start, end)
            if !transcribedRanges.contains(key) {
                transcribedRanges.insert(key)
                let seg = group.first!
                let colorIndex = labelToIndex[seg.speaker.label] ?? 0
                pendingTranscriptions.append((start, end, seg.speaker.label, seg.identification, colorIndex))
            }
        }

        // Start the serial drain loop if not already running
        guard !pendingTranscriptions.isEmpty, transcriptionTask == nil else { return }
        isTranscribing = true
        drainTranscriptionQueue()
    }

    /// Serial transcription loop — processes one segment at a time.
    /// New items can be appended to `pendingTranscriptions` while this runs;
    /// the loop picks them up because await points yield the main actor.
    /// Actual ASR inference runs in a detached task to avoid blocking the UI.
    private func drainTranscriptionQueue() {
        guard let asrManager else { return }
        let samples = audioSamples
        transcriptionTask = Task {
            while !pendingTranscriptions.isEmpty {
                let group = pendingTranscriptions.removeFirst()
                let duration = group.end - group.start
                guard duration >= 0.5 else { continue }

                let startSample = Int(group.start * 16000.0)
                let endSample = min(Int(group.end * 16000.0), samples.count)
                guard startSample < endSample else { continue }
                let slice = Array(samples[startSample..<endSample])

                // Run ASR off the main actor so CoreML doesn't block the UI
                // Safe: only one transcription runs at a time (serial drain loop)
                nonisolated(unsafe) let asr = asrManager
                nonisolated(unsafe) let audioSlice = slice
                let text: String? = await Task.detached(priority: .userInitiated) { @Sendable in
                    guard let result = try? await asr.transcribe(audioSlice, source: .microphone) else { return nil }
                    let t = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    return t.isEmpty ? nil : t
                }.value

                guard let text else { continue }

                let name = self.displayName(for: group.identification, fallback: group.speakerLabel)
                let (kind, conf) = self.identificationFields(group.identification)

                self.transcriptLines.append(TranscriptLine(
                    start: group.start, end: group.end,
                    speakerLabel: group.speakerLabel,
                    speakerID: group.identification.speakerID,
                    displayName: name,
                    text: text,
                    colorIndex: group.colorIndex,
                    identificationKind: kind,
                    confidence: conf
                ))
                self.transcriptLines.sort { $0.start < $1.start }
            }

            self.transcriptionTask = nil
            self.isTranscribing = false
            if !self.isProcessing {
                self.statusMessage = String(
                    format: "Done. %d segments, %d speakers, %d transcript lines.",
                    self.segments.count, self.speakerCount, self.transcriptLines.count
                )
            }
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

    func assignName(speakerKey: String, name: String) {
        guard let result = lastResult, let session else { return }

        // If key is an existing profile ID, just rename it
        if let idx = profiles.firstIndex(where: { $0.id == speakerKey }) {
            profiles[idx].name = name
            saveProfiles()
            updateDisplaySegments()
            updateTranscriptNames()
            return
        }

        // Key is a raw cluster label — find segments to pin
        let snapshot = result.segments
            .filter { $0.speaker.label == speakerKey }
            .map { ($0.start, $0.end) }
        guard !snapshot.isEmpty else { return }

        let profile = findOrCreateProfile(name: name)
        session.pinSegments(snapshot, toSpeaker: profile)
        saveProfiles()

        // Optimistic: mark all segments for this label as pinned
        optimisticUpdate(speakerID: profile.id, displayName: profile.name, ranges: snapshot)
        // During streaming, next process() picks up the pin; otherwise reprocess now
        if !isProcessing { backgroundReprocess(session: session) }
    }

    func unpinSpeaker(key: String) {
        guard let result = lastResult, let session else { return }
        let timeRanges = result.segments
            .filter {
                if case .pinned(let id) = $0.identification { return id == key }
                return false
            }
            .map { ($0.start, $0.end) }
        guard !timeRanges.isEmpty else { return }
        session.unpinSegments(timeRanges)

        // Optimistic: mark unpinned segments as unknown
        optimisticUnpin(ranges: timeRanges)
        if !isProcessing { backgroundReprocess(session: session) }
    }

    func mergeSpeaker(sourceKey: String, intoKey targetKey: String) {
        guard let session, let result = lastResult else { return }

        let snapshot = result.segments
            .filter { ($0.identification.speakerID ?? $0.speaker.label) == sourceKey }
            .map { ($0.start, $0.end) }
        guard !snapshot.isEmpty else { return }

        let profile = findOrCreateProfileByKey(targetKey)
        session.pinSegments(snapshot, toSpeaker: profile)
        saveProfiles()

        optimisticUpdate(speakerID: profile.id, displayName: profile.name, ranges: snapshot)
        if !isProcessing { backgroundReprocess(session: session) }
    }

    func reassignSegment(start: Double, end: Double, toKey: String) {
        guard let session else { return }

        let profile = findOrCreateProfileByKey(toKey)
        session.pinSegments([(start, end)], toSpeaker: profile)
        saveProfiles()

        optimisticUpdate(speakerID: profile.id, displayName: profile.name, ranges: [(start, end)])
        if !isProcessing { backgroundReprocess(session: session) }
    }

    // MARK: - Optimistic UI

    /// Immediately update display for pinned segments before background reprocess.
    private func optimisticUpdate(speakerID: String, displayName: String, ranges: [(Double, Double)]) {
        for i in segments.indices {
            for range in ranges {
                if segments[i].start < range.1 && segments[i].end > range.0 {
                    segments[i] = DisplaySegment(
                        start: segments[i].start, end: segments[i].end,
                        speakerLabel: segments[i].speakerLabel,
                        speakerID: speakerID,
                        displayName: displayName,
                        colorIndex: segments[i].colorIndex,
                        identificationKind: .pinned,
                        confidence: nil
                    )
                }
            }
        }
        transcriptLines = transcriptLines.map { line in
            for range in ranges {
                if line.start < range.1 && line.end > range.0 {
                    return TranscriptLine(
                        start: line.start, end: line.end,
                        speakerLabel: line.speakerLabel,
                        speakerID: speakerID,
                        displayName: displayName,
                        text: line.text,
                        colorIndex: line.colorIndex,
                        identificationKind: .pinned,
                        confidence: nil
                    )
                }
            }
            return line
        }
    }

    /// Immediately mark unpinned segments as unknown.
    private func optimisticUnpin(ranges: [(Double, Double)]) {
        for i in segments.indices {
            for range in ranges {
                if segments[i].start < range.1 && segments[i].end > range.0 {
                    segments[i] = DisplaySegment(
                        start: segments[i].start, end: segments[i].end,
                        speakerLabel: segments[i].speakerLabel,
                        speakerID: nil,
                        displayName: segments[i].speakerLabel,
                        colorIndex: segments[i].colorIndex,
                        identificationKind: .unknown,
                        confidence: nil
                    )
                }
            }
        }
    }

    /// Background reprocess: re-cluster + apply identification, then update UI.
    /// Coalesced via version counter — rapid pin/unpin/merge actions only apply
    /// the latest result, discarding stale ones.
    private func backgroundReprocess(session: DiarizationSession) {
        reprocessVersion += 1
        let version = reprocessVersion
        Task.detached {
            let result = session.reprocess()
            await MainActor.run { [weak self] in
                guard let self, self.reprocessVersion == version else { return }
                self.lastResult = result
                self.updateDisplaySegments()
                self.updateTranscriptNames()
                if !self.isProcessing {
                    self.statusMessage = String(
                        format: "Done. %d segments, %d speakers.",
                        result.segments.count, result.speakers.count
                    )
                }
            }
        }
    }

    // MARK: - Profile Helpers

    private func findOrCreateProfile(name: String) -> UIProfile {
        if let existing = profiles.first(where: { $0.name == name }) {
            return existing
        }
        let profile = UIProfile(id: UUID().uuidString, name: name, embeddings: [])
        profiles.append(profile)
        return profile
    }

    private func findOrCreateProfileByKey(_ key: String) -> UIProfile {
        if let existing = profiles.first(where: { $0.id == key }) {
            return existing
        }
        let name = displayNameForKey(key)
        return findOrCreateProfile(name: name)
    }

    func profileEmbeddingCount(for name: String) -> Int {
        profiles.first(where: { $0.name == name })?.embeddings.count ?? 0
    }

    // MARK: - Private Helpers

    private func displayNameForKey(_ key: String) -> String {
        if let profile = profiles.first(where: { $0.id == key }) {
            return profile.name
        }
        guard let result = lastResult else { return key }
        if let seg = result.segments.first(where: { $0.speaker.label == key }) {
            return displayName(for: seg.identification, fallback: key)
        }
        return key
    }

    private func identificationFields(
        _ identification: SpeakerIdentification
    ) -> (IdentificationKind, Float?) {
        switch identification {
        case .unknown: (.unknown, nil)
        case .autoMatched(_, let confidence): (.autoMatched, confidence)
        case .pinned: (.pinned, nil)
        }
    }

    private func displayName(for identification: SpeakerIdentification, fallback: String) -> String {
        switch identification {
        case .unknown:
            return fallback
        case .autoMatched(let speakerID, _):
            return profiles.first(where: { $0.id == speakerID })?.name ?? fallback
        case .pinned(let speakerID):
            return profiles.first(where: { $0.id == speakerID })?.name ?? fallback
        }
    }

    private func updateDisplaySegments() {
        guard let result = lastResult else { return }

        // Group by effective identity (profile ID or raw label for unknowns)
        var seenKeys = Set<String>()
        var effectiveKeys = [String]()
        for seg in result.segments {
            let key = seg.identification.speakerID ?? seg.speaker.label
            if seenKeys.insert(key).inserted {
                effectiveKeys.append(key)
            }
        }
        let keyToIndex = Dictionary(uniqueKeysWithValues: effectiveKeys.enumerated().map { ($1, $0) })

        segments = result.segments.map { seg in
            let key = seg.identification.speakerID ?? seg.speaker.label
            let idx = keyToIndex[key] ?? 0
            let name = displayName(for: seg.identification, fallback: seg.speaker.label)
            let (kind, conf) = identificationFields(seg.identification)
            return DisplaySegment(
                start: seg.start, end: seg.end,
                speakerLabel: seg.speaker.label,
                speakerID: seg.identification.speakerID,
                displayName: name,
                colorIndex: idx,
                identificationKind: kind,
                confidence: conf
            )
        }
        speakerCount = effectiveKeys.count
        matchedCount = effectiveKeys.filter { key in
            profiles.contains { $0.id == key }
        }.count
    }

    private func updateTranscriptNames() {
        guard let result = lastResult else { return }

        // Build effective speaker keys for consistent color assignment
        var seenKeys = Set<String>()
        var effectiveKeys = [String]()
        for seg in result.segments {
            let key = seg.identification.speakerID ?? seg.speaker.label
            if seenKeys.insert(key).inserted {
                effectiveKeys.append(key)
            }
        }
        let keyToIndex = Dictionary(uniqueKeysWithValues: effectiveKeys.enumerated().map { ($1, $0) })

        struct LabelInfo {
            let name: String
            let speakerID: String?
            let kind: IdentificationKind
            let confidence: Float?
            let colorIndex: Int
        }
        var labelInfo = [String: LabelInfo]()
        for seg in result.segments {
            if labelInfo[seg.speaker.label] == nil {
                let key = seg.identification.speakerID ?? seg.speaker.label
                let name = displayName(for: seg.identification, fallback: seg.speaker.label)
                let (kind, conf) = identificationFields(seg.identification)
                labelInfo[seg.speaker.label] = LabelInfo(
                    name: name, speakerID: seg.identification.speakerID,
                    kind: kind, confidence: conf,
                    colorIndex: keyToIndex[key] ?? 0
                )
            }
        }
        transcriptLines = transcriptLines.map { line in
            guard let info = labelInfo[line.speakerLabel] else { return line }
            return TranscriptLine(
                start: line.start, end: line.end,
                speakerLabel: line.speakerLabel,
                speakerID: info.speakerID,
                displayName: info.name,
                text: line.text,
                colorIndex: info.colorIndex,
                identificationKind: info.kind,
                confidence: info.confidence
            )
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

    private func exportEnrichedEmbeddings(from result: DiarResult) {
        var changed = false
        for i in 0..<profiles.count {
            if let embs = result.enrichedEmbeddings(for: profiles[i]) {
                profiles[i].embeddings = embs
                changed = true
            }
        }
        if changed { saveProfiles() }
    }
}
