// Tests for speaker identity tracking: SpeakerIdentification, DiarizationResult
// enrichment, and DiarizationSegment identification.

import Testing
import Foundation
@testable import AxiiDiarization

@Suite("Speaker Tracking")
struct SpeakerTrackingTests {

    // MARK: - SpeakerIdentification

    @Test("Unknown identification is default")
    func unknownDefault() {
        let seg = DiarizationSegment(
            start: 0, end: 1,
            speaker: Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])
        )
        if case .unknown = seg.identification {
            // ok
        } else {
            Issue.record("Expected .unknown, got \(seg.identification)")
        }
    }

    @Test("Pinned identification carries speaker ID")
    func pinnedIdentification() {
        let seg = DiarizationSegment(
            start: 0, end: 1,
            speaker: Speaker(label: "SPEAKER_00", embedding: [1, 0, 0]),
            identification: .pinned(speakerID: "charlie-123")
        )
        if case .pinned(let id) = seg.identification {
            #expect(id == "charlie-123")
        } else {
            Issue.record("Expected .pinned")
        }
    }

    @Test("AutoMatched identification carries speaker ID and confidence")
    func autoMatchedIdentification() {
        let seg = DiarizationSegment(
            start: 0, end: 1,
            speaker: Speaker(label: "SPEAKER_00", embedding: [1, 0, 0]),
            identification: .autoMatched(speakerID: "abc", confidence: 0.85)
        )
        if case .autoMatched(let id, let conf) = seg.identification {
            #expect(id == "abc")
            #expect(conf > 0.8)
        } else {
            Issue.record("Expected .autoMatched")
        }
    }

    // MARK: - DiarizationResult enriched embeddings

    @Test("Enriched embeddings accessible via profile")
    func enrichedEmbeddingsViaProfile() {
        let profile = TestProfile(id: "alice", name: "Alice", embeddings: [[1, 0, 0]])
        let result = DiarizationResult(
            segments: [], speakers: [],
            enrichedEmbeddings: ["alice": [[1, 0, 0], [0.9, 0.1, 0]]]
        )
        let embs = result.enrichedEmbeddings(for: profile)
        #expect(embs != nil)
        #expect(embs?.count == 2)
    }

    @Test("Enriched embeddings returns nil for unregistered profile")
    func enrichedEmbeddingsNilForUnregistered() {
        let profile = TestProfile(id: "unknown", name: "Unknown", embeddings: [])
        let result = DiarizationResult(
            segments: [], speakers: [],
            enrichedEmbeddings: ["alice": [[1, 0, 0]]]
        )
        #expect(result.enrichedEmbeddings(for: profile) == nil)
    }

    @Test("Empty result has no enriched embeddings")
    func emptyResultNoEnrichedEmbeddings() {
        let profile = TestProfile(id: "alice", name: "Alice", embeddings: [])
        let result = DiarizationResult(segments: [], speakers: [])
        #expect(result.enrichedEmbeddings(for: profile) == nil)
    }

    // MARK: - RegisteredSpeaker conforms to SpeakerProfile

    @Test("RegisteredSpeaker has correct id and embeddings")
    func registeredSpeakerProfile() {
        let reg = RegisteredSpeaker(id: "test-123", embeddings: [[1, 0], [0, 1]])
        #expect(reg.id == "test-123")
        #expect(reg.embeddings.count == 2)
    }

    // MARK: - Session register and pin (unit-level, no pipeline)

    @Test("SpeakerMatcher matches registered speaker by embedding")
    func matcherMatchesRegisteredSpeaker() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])]
        let registered = [RegisteredSpeaker(id: "alice", embeddings: [[1, 0, 0]])]
        let matches = SpeakerMatcher.match(speakers: speakers, against: registered)
        #expect(matches.count == 1)
        #expect(matches[0].profile?.id == "alice")
        #expect(matches[0].confidence > 0.9)
    }

    @Test("SpeakerMatcher does not match orthogonal registered speaker")
    func matcherNoMatchOrthogonal() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])]
        let registered = [RegisteredSpeaker(id: "bob", embeddings: [[0, 1, 0]])]
        let matches = SpeakerMatcher.match(speakers: speakers, against: registered)
        #expect(matches[0].profile == nil)
    }

    @Test("Multiple registered speakers matched to correct clusters")
    func multipleRegisteredSpeakers() {
        let speakers = [
            Speaker(label: "SPEAKER_00", embedding: [1, 0, 0]),
            Speaker(label: "SPEAKER_01", embedding: [0, 1, 0]),
        ]
        let registered = [
            RegisteredSpeaker(id: "alice", embeddings: [[1, 0, 0]]),
            RegisteredSpeaker(id: "bob", embeddings: [[0, 1, 0]]),
        ]
        let matches = SpeakerMatcher.match(speakers: speakers, against: registered)
        let ids = Set(matches.compactMap { $0.profile?.id })
        #expect(ids == ["alice", "bob"])
    }
}
