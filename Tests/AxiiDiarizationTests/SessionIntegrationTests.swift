// Integration tests for DiarizationSession speaker identity tracking.
// Uses real models + real audio (TestData/hard/cjfer.wav, 15 speakers).
// Skips gracefully when models aren't present.

@preconcurrency import AVFoundation
import Foundation
import Testing

@testable import AxiiDiarization

// MARK: - Helpers

private func projectRoot() -> URL {
    // #filePath → .../Tests/AxiiDiarizationTests/SessionIntegrationTests.swift
    URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // AxiiDiarizationTests/
        .deletingLastPathComponent()  // Tests/
        .deletingLastPathComponent()  // project root
}

private func loadPipeline() -> DiarizationPipeline? {
    let root = projectRoot()
    let sortformer = root.appendingPathComponent("Models/sortformer_4spk_v21.mlpackage").path
    let resnet = root.appendingPathComponent("Models/wespeaker_resnet34.mlpackage").path

    guard FileManager.default.fileExists(atPath: sortformer),
        FileManager.default.fileExists(atPath: resnet)
    else { return nil }

    return try? DiarizationPipeline(
        sortformerModelPath: sortformer,
        embModelPath: resnet,
        windowDuration: 10.0
    )
}

private func loadWAV(name: String, maxSeconds: Double = .infinity) throws -> [Float] {
    let url = projectRoot().appendingPathComponent("TestData/hard/\(name).wav")
    guard FileManager.default.fileExists(atPath: url.path) else {
        throw CocoaError(.fileNoSuchFile)
    }

    let file = try AVAudioFile(forReading: url)
    let srcFormat = file.processingFormat
    let frameCount = AVAudioFrameCount(file.length)

    guard let targetFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false
    ) else { throw CocoaError(.formatting) }

    guard let converter = AVAudioConverter(from: srcFormat, to: targetFormat) else {
        throw CocoaError(.formatting)
    }

    guard let srcBuffer = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: frameCount) else {
        throw CocoaError(.formatting)
    }
    try file.read(into: srcBuffer)

    let ratio = 16000.0 / srcFormat.sampleRate
    let outputFrames = AVAudioFrameCount(Double(frameCount) * ratio)
    guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outputFrames)
    else { throw CocoaError(.formatting) }

    var convError: NSError?
    converter.convert(to: outBuffer, error: &convError) { _, outStatus in
        outStatus.pointee = .haveData
        return srcBuffer
    }
    if let convError { throw convError }

    guard let channelData = outBuffer.floatChannelData else { throw CocoaError(.formatting) }
    let totalSamples = Int(outBuffer.frameLength)
    let maxSamples = min(totalSamples, Int(maxSeconds * 16000))
    return Array(UnsafeBufferPointer(start: channelData[0], count: maxSamples))
}

// MARK: - Tests

@Suite("Session Integration", .serialized)
struct SessionIntegrationTests {
    // Loaded once, shared across all tests
    nonisolated(unsafe) static let pipeline: DiarizationPipeline? = loadPipeline()
    static let audio: [Float]? = try? loadWAV(name: "cjfer", maxSeconds: 300)

    /// Feed audio in chunks and process. Returns session + final result.
    private func processAudio(
        session: DiarizationSession, audio: [Float], chunkSize: Int = 16000 * 15
    ) -> DiarizationResult {
        var offset = 0
        var result = DiarizationResult(segments: [], speakers: [])
        while offset < audio.count {
            let end = min(offset + chunkSize, audio.count)
            session.addAudio(Array(audio[offset..<end]))
            result = session.process()
            offset = end
        }
        return result
    }

    // MARK: - Tests

    @Test("Process produces segments with unknown identification")
    func processProducesUnknown() throws {
        let pipeline = try #require(Self.pipeline, "Models not found — skipping")
        let audio = try #require(Self.audio, "Audio not found — skipping")

        let session = pipeline.createSession()
        let result = processAudio(session: session, audio: audio)

        #expect(!result.segments.isEmpty, "Should produce segments")
        #expect(result.speakers.count >= 2, "Should detect multiple speakers")

        for seg in result.segments {
            if case .unknown = seg.identification { /* ok */ }
            else { Issue.record("Expected .unknown, got \(seg.identification)") }
        }
    }

    @Test("Register speaker with cluster embedding enables auto-matching")
    func registerEnablesAutoMatch() throws {
        let pipeline = try #require(Self.pipeline, "Models not found — skipping")
        let audio = try #require(Self.audio, "Audio not found — skipping")

        let session = pipeline.createSession()
        let result1 = processAudio(session: session, audio: audio)
        #expect(!result1.speakers.isEmpty)

        // Register first speaker with its cluster centroid
        let target = result1.speakers[0]
        let profile = TestProfile(
            id: "auto-match-test", name: "Alice",
            embeddings: [target.embedding]
        )
        session.registerSpeaker(profile)
        let result2 = session.reprocess()

        let matched = result2.segments.filter {
            if case .autoMatched(let id, _) = $0.identification { return id == "auto-match-test" }
            return false
        }
        #expect(!matched.isEmpty, "Should auto-match segments to the registered speaker")

        // Confidence should be high (same embedding)
        if case .autoMatched(_, let conf) = matched[0].identification {
            #expect(conf > 0.5, "Confidence should be high for identical embedding")
        }
    }

    @Test("Pin segments produces pinned identification after reprocess")
    func pinProducesPinned() throws {
        let pipeline = try #require(Self.pipeline, "Models not found — skipping")
        let audio = try #require(Self.audio, "Audio not found — skipping")

        let session = pipeline.createSession()
        let result1 = processAudio(session: session, audio: audio)

        // Pin first speaker's segments
        let targetLabel = result1.speakers[0].label
        let snapshot = result1.segments
            .filter { $0.speaker.label == targetLabel }
            .map { ($0.start, $0.end) }
        #expect(!snapshot.isEmpty)

        let profile = TestProfile(id: "pin-test", name: "Bob", embeddings: [])
        session.pinSegments(snapshot, toSpeaker: profile)
        let result2 = session.reprocess()

        let pinned = result2.segments.filter {
            if case .pinned(let id) = $0.identification { return id == "pin-test" }
            return false
        }
        #expect(!pinned.isEmpty, "Pinned segments should appear after reprocess")
    }

    @Test("captureEmbeddings captures correct speaker embedding")
    func captureEmbeddingsCorrectness() throws {
        let pipeline = try #require(Self.pipeline, "Models not found — skipping")
        let audio = try #require(Self.audio, "Audio not found — skipping")

        let session = pipeline.createSession()
        let result = processAudio(session: session, audio: audio)
        #expect(result.speakers.count >= 2)

        // Pin first speaker with empty embeddings
        let target = result.speakers[0]
        let snapshot = result.segments
            .filter { $0.speaker.label == target.label }
            .map { ($0.start, $0.end) }

        let profile = TestProfile(id: "capture-test", name: "Charlie", embeddings: [])
        session.pinSegments(snapshot, toSpeaker: profile)

        // Verify embeddings were captured
        let registered = session.registeredSpeakers.first { $0.id == "capture-test" }
        #expect(registered != nil)
        #expect(!registered!.embeddings.isEmpty, "Should have captured embeddings from pinned segments")

        // Captured embeddings should be similar to the target speaker's centroid
        let centroid = SpeakerMatcher.centroid(from: registered!.embeddings)
        let simToTarget = SpeakerMatcher.cosineSimilarity(centroid, target.embedding)
        #expect(simToTarget > 0.3, "Captured embeddings should be similar to target speaker (got \(simToTarget))")

        // And dissimilar to a different speaker
        if result.speakers.count >= 2 {
            let other = result.speakers[1]
            let simToOther = SpeakerMatcher.cosineSimilarity(centroid, other.embedding)
            #expect(
                simToTarget > simToOther,
                "Captured embedding should be more similar to target (\(simToTarget)) than other (\(simToOther))"
            )
        }
    }

    @Test("Pinned segments survive re-clustering after more audio")
    func pinnedSurviveReClustering() throws {
        let pipeline = try #require(Self.pipeline, "Models not found — skipping")
        let audio = try #require(Self.audio, "Audio not found — skipping")

        // Process first half
        let half = audio.count / 2
        let session = pipeline.createSession()
        session.addAudio(Array(audio[0..<half]))
        let result1 = session.process()
        #expect(!result1.segments.isEmpty)

        // Pin a speaker
        let targetLabel = result1.speakers[0].label
        let snapshot = result1.segments
            .filter { $0.speaker.label == targetLabel }
            .map { ($0.start, $0.end) }
        let profile = TestProfile(id: "survive-test", name: "Dave", embeddings: [])
        session.pinSegments(snapshot, toSpeaker: profile)

        // Feed second half — re-clusters everything
        session.addAudio(Array(audio[half..<audio.count]))
        let result2 = session.process()

        // Pinned segments should still be pinned
        let pinned = result2.segments.filter {
            if case .pinned(let id) = $0.identification { return id == "survive-test" }
            return false
        }
        #expect(!pinned.isEmpty, "Pinned segments should survive re-clustering")
    }

    @Test("Captured embeddings enable auto-matching on new audio")
    func capturedEnableAutoMatch() throws {
        let pipeline = try #require(Self.pipeline, "Models not found — skipping")
        let audio = try #require(Self.audio, "Audio not found — skipping")

        // Process first half
        let half = audio.count / 2
        let session = pipeline.createSession()
        session.addAudio(Array(audio[0..<half]))
        let result1 = session.process()
        #expect(!result1.segments.isEmpty)

        // Pin a speaker (empty profile — captureEmbeddings provides the voice)
        let targetLabel = result1.speakers[0].label
        let snapshot = result1.segments
            .filter { $0.speaker.label == targetLabel }
            .map { ($0.start, $0.end) }
        let profile = TestProfile(id: "propagate-test", name: "Eve", embeddings: [])
        session.pinSegments(snapshot, toSpeaker: profile)

        // Feed second half — new segments should auto-match
        session.addAudio(Array(audio[half..<audio.count]))
        let result2 = session.process()

        let matched = result2.segments.filter {
            if case .autoMatched(let id, _) = $0.identification { return id == "propagate-test" }
            return false
        }
        let pinned = result2.segments.filter {
            if case .pinned(let id) = $0.identification { return id == "propagate-test" }
            return false
        }
        let identified = matched.count + pinned.count
        #expect(identified > snapshot.count, "Should have more identified segments than just pinned ones (auto-matching propagated)")
    }

    @Test("Unpin reverts identification")
    func unpinReverts() throws {
        let pipeline = try #require(Self.pipeline, "Models not found — skipping")
        let audio = try #require(Self.audio, "Audio not found — skipping")

        let session = pipeline.createSession()
        let result1 = processAudio(session: session, audio: audio)

        // Pin a speaker
        let targetLabel = result1.speakers[0].label
        let snapshot = result1.segments
            .filter { $0.speaker.label == targetLabel }
            .map { ($0.start, $0.end) }
        let profile = TestProfile(id: "unpin-test", name: "Frank", embeddings: [])
        session.pinSegments(snapshot, toSpeaker: profile)

        let result2 = session.reprocess()
        let pinnedBefore = result2.segments.filter {
            if case .pinned(let id) = $0.identification { return id == "unpin-test" }
            return false
        }
        #expect(!pinnedBefore.isEmpty, "Should have pinned segments before unpin")

        // Unpin
        session.unpinSegments(snapshot)
        let result3 = session.reprocess()

        let pinnedAfter = result3.segments.filter {
            if case .pinned(let id) = $0.identification { return id == "unpin-test" }
            return false
        }
        #expect(pinnedAfter.isEmpty, "No segments should be pinned after unpin")
    }

    @Test("Re-pin to different speaker corrects identification")
    func repinCorrects() throws {
        let pipeline = try #require(Self.pipeline, "Models not found — skipping")
        let audio = try #require(Self.audio, "Audio not found — skipping")

        let session = pipeline.createSession()
        let result1 = processAudio(session: session, audio: audio)
        #expect(result1.segments.count >= 2)

        // Pin first segment to speaker A
        let seg = result1.segments[0]
        let range = [(seg.start, seg.end)]
        let profileA = TestProfile(id: "speaker-A", name: "A", embeddings: [])
        session.pinSegments(range, toSpeaker: profileA)

        let result2 = session.reprocess()
        let pinnedA = result2.segments.first {
            $0.start == seg.start && $0.end == seg.end
        }
        if case .pinned(let id) = pinnedA?.identification {
            #expect(id == "speaker-A")
        } else {
            Issue.record("Expected .pinned(speaker-A)")
        }

        // Re-pin same range to speaker B
        let profileB = TestProfile(id: "speaker-B", name: "B", embeddings: [])
        session.pinSegments(range, toSpeaker: profileB)
        let result3 = session.reprocess()

        let pinnedB = result3.segments.first {
            $0.start == seg.start && $0.end == seg.end
        }
        if case .pinned(let id) = pinnedB?.identification {
            #expect(id == "speaker-B", "Should be re-pinned to speaker B")
        } else {
            Issue.record("Expected .pinned(speaker-B)")
        }
    }

    @Test("Finalize returns enriched embeddings for pinned speaker")
    func finalizeEnrichedEmbeddings() throws {
        let pipeline = try #require(Self.pipeline, "Models not found — skipping")
        let audio = try #require(Self.audio, "Audio not found — skipping")

        let session = pipeline.createSession()
        let result1 = processAudio(session: session, audio: audio)

        // Pin a speaker
        let targetLabel = result1.speakers[0].label
        let snapshot = result1.segments
            .filter { $0.speaker.label == targetLabel }
            .map { ($0.start, $0.end) }
        let profile = TestProfile(id: "enrich-test", name: "Grace", embeddings: [])
        session.pinSegments(snapshot, toSpeaker: profile)

        let finalResult = session.finalize()
        let enriched = finalResult.enrichedEmbeddings(for: profile)
        #expect(enriched != nil, "Should have enriched embeddings after finalize")
        #expect(!enriched!.isEmpty, "Enriched embeddings should not be empty")
    }

    @Test("Known speakers match from session start")
    func knownSpeakersMatchFromStart() throws {
        let pipeline = try #require(Self.pipeline, "Models not found — skipping")
        let audio = try #require(Self.audio, "Audio not found — skipping")

        // First pass: get speaker embeddings
        let session1 = pipeline.createSession()
        let baseline = processAudio(session: session1, audio: audio)
        #expect(!baseline.speakers.isEmpty)

        // Create profiles from baseline speakers
        let profiles = baseline.speakers.prefix(2).enumerated().map { i, speaker in
            TestProfile(
                id: "known-\(i)", name: "Known\(i)",
                embeddings: [speaker.embedding]
            )
        }

        // Second pass: create session with known speakers
        let session2 = pipeline.createSession(knownSpeakers: profiles)
        let result = processAudio(session: session2, audio: audio)

        let matched = result.segments.filter {
            if case .autoMatched = $0.identification { return true }
            return false
        }
        #expect(!matched.isEmpty, "Should auto-match segments to known speakers from session start")
    }
}
