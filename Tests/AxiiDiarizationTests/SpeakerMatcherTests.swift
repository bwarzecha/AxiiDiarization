// Tests for SpeakerMatcher: protocol, matching, embedding math.

import Testing
import Foundation
@testable import AxiiDiarization

// Test profile conforming to SpeakerProfile protocol
struct TestProfile: SpeakerProfile, Sendable {
    let id: String
    let name: String
    var embeddings: [[Float]]
}

@Suite("SpeakerMatcher")
struct SpeakerMatcherTests {

    // MARK: - Cosine Similarity

    @Test("Identical vectors have similarity 1.0")
    func cosineIdentical() {
        let a: [Float] = [1, 0, 0]
        let sim = SpeakerMatcher.cosineSimilarity(a, a)
        #expect(abs(sim - 1.0) < 1e-5)
    }

    @Test("Orthogonal vectors have similarity 0.0")
    func cosineOrthogonal() {
        let sim = SpeakerMatcher.cosineSimilarity([1, 0, 0], [0, 1, 0])
        #expect(abs(sim) < 1e-5)
    }

    @Test("Opposite vectors have similarity -1.0")
    func cosineOpposite() {
        let sim = SpeakerMatcher.cosineSimilarity([1, 0, 0], [-1, 0, 0])
        #expect(abs(sim - (-1.0)) < 1e-5)
    }

    @Test("Empty vectors return 0")
    func cosineEmpty() {
        let sim = SpeakerMatcher.cosineSimilarity([], [])
        #expect(sim == 0)
    }

    @Test("Different length vectors return 0")
    func cosineMismatch() {
        let sim = SpeakerMatcher.cosineSimilarity([1, 0], [1, 0, 0])
        #expect(sim == 0)
    }

    // MARK: - L2 Normalize

    @Test("L2 normalize produces unit vector")
    func l2NormUnit() {
        let v: [Float] = [3, 4]
        let n = SpeakerMatcher.l2Normalize(v)
        let norm = sqrt(n.reduce(0) { $0 + $1 * $1 })
        #expect(abs(norm - 1.0) < 1e-5)
        #expect(abs(n[0] - 0.6) < 1e-5)
        #expect(abs(n[1] - 0.8) < 1e-5)
    }

    @Test("L2 normalize of zero vector returns zero vector")
    func l2NormZero() {
        let n = SpeakerMatcher.l2Normalize([0, 0, 0])
        #expect(n == [0, 0, 0])
    }

    @Test("Already normalized vector is unchanged")
    func l2NormAlreadyNormalized() {
        let v: [Float] = [1, 0, 0]
        let n = SpeakerMatcher.l2Normalize(v)
        for i in 0..<3 {
            #expect(abs(n[i] - v[i]) < 1e-6)
        }
    }

    // MARK: - Centroid

    @Test("Centroid of single embedding is normalized version")
    func centroidSingle() {
        let embs: [[Float]] = [[3, 4, 0]]
        let c = SpeakerMatcher.centroid(from: embs)
        let norm = sqrt(c.reduce(0) { $0 + $1 * $1 })
        #expect(abs(norm - 1.0) < 1e-5)
        #expect(abs(c[0] - 0.6) < 1e-5)
    }

    @Test("Centroid of identical embeddings equals normalized embedding")
    func centroidIdentical() {
        let embs: [[Float]] = [[1, 0, 0], [1, 0, 0], [1, 0, 0]]
        let c = SpeakerMatcher.centroid(from: embs)
        #expect(abs(c[0] - 1.0) < 1e-5)
        #expect(abs(c[1]) < 1e-5)
    }

    @Test("Centroid of empty returns empty")
    func centroidEmpty() {
        let c = SpeakerMatcher.centroid(from: [])
        #expect(c.isEmpty)
    }

    // MARK: - Matching

    @Test("Perfect match returns confidence near 1.0")
    func matchPerfect() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])]
        let profiles = [TestProfile(id: "alice", name: "Alice", embeddings: [[1, 0, 0]])]
        let matches = SpeakerMatcher.match(speakers: speakers, against: profiles)
        #expect(matches.count == 1)
        #expect(matches[0].profile?.name == "Alice")
        #expect(matches[0].confidence > 0.99)
    }

    @Test("Orthogonal speakers don't match (below threshold)")
    func matchOrthogonal() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])]
        let profiles = [TestProfile(id: "alice", name: "Alice", embeddings: [[0, 1, 0]])]
        let matches = SpeakerMatcher.match(speakers: speakers, against: profiles)
        #expect(matches[0].profile == nil)
        #expect(matches[0].confidence == 0)
    }

    @Test("Empty profiles returns all unmatched")
    func matchNoProfiles() {
        let speakers = [
            Speaker(label: "SPEAKER_00", embedding: [1, 0, 0]),
            Speaker(label: "SPEAKER_01", embedding: [0, 1, 0]),
        ]
        let matches = SpeakerMatcher.match(speakers: speakers, against: [TestProfile]())
        #expect(matches.count == 2)
        #expect(matches.allSatisfy { $0.profile == nil })
    }

    @Test("Empty speakers returns empty")
    func matchNoSpeakers() {
        let profiles = [TestProfile(id: "alice", name: "Alice", embeddings: [[1, 0, 0]])]
        let matches = SpeakerMatcher.match(speakers: [], against: profiles)
        #expect(matches.isEmpty)
    }

    @Test("Greedy assignment: each profile matched at most once")
    func matchGreedy() {
        // Two speakers near the same profile — only one should match
        let speakers = [
            Speaker(label: "SPEAKER_00", embedding: [1.0, 0.1, 0]),
            Speaker(label: "SPEAKER_01", embedding: [0.9, 0.2, 0]),
        ]
        let profiles = [TestProfile(id: "alice", name: "Alice", embeddings: [[1, 0, 0]])]
        let matches = SpeakerMatcher.match(speakers: speakers, against: profiles)
        let matched = matches.filter { $0.profile != nil }
        #expect(matched.count == 1)
    }

    @Test("Multiple profiles matched correctly")
    func matchMultiple() {
        let speakers = [
            Speaker(label: "SPEAKER_00", embedding: [1, 0, 0]),
            Speaker(label: "SPEAKER_01", embedding: [0, 1, 0]),
        ]
        let profiles = [
            TestProfile(id: "alice", name: "Alice", embeddings: [[1, 0, 0]]),
            TestProfile(id: "bob", name: "Bob", embeddings: [[0, 1, 0]]),
        ]
        let matches = SpeakerMatcher.match(speakers: speakers, against: profiles)
        let names = Set(matches.compactMap { $0.profile?.name })
        #expect(names == ["Alice", "Bob"])
    }

    @Test("Custom threshold affects matching")
    func matchCustomThreshold() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0.5, 0])]
        let profiles = [TestProfile(id: "alice", name: "Alice", embeddings: [[1, 0, 0]])]

        // Default threshold (0.25) should match
        let matchLow = SpeakerMatcher.match(speakers: speakers, against: profiles, threshold: 0.25)
        #expect(matchLow[0].profile != nil)

        // Very high threshold should not match
        let matchHigh = SpeakerMatcher.match(speakers: speakers, against: profiles, threshold: 0.99)
        #expect(matchHigh[0].profile == nil)
    }

    @Test("Results sorted by confidence descending")
    func matchSortedByConfidence() {
        let speakers = [
            Speaker(label: "SPEAKER_00", embedding: [0.5, 0.5, 0]),  // mediocre match
            Speaker(label: "SPEAKER_01", embedding: [1, 0, 0]),      // perfect match
        ]
        let profiles = [
            TestProfile(id: "alice", name: "Alice", embeddings: [[1, 0, 0]]),
            TestProfile(id: "bob", name: "Bob", embeddings: [[0.5, 0.5, 0]]),
        ]
        let matches = SpeakerMatcher.match(speakers: speakers, against: profiles)
        #expect(matches[0].confidence >= matches[1].confidence)
    }

    @Test("Profile with multiple embeddings uses centroid")
    func matchMultipleEmbeddings() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])]
        // Profile has embeddings near [1,0,0] — centroid should be close
        let profiles = [TestProfile(id: "alice", name: "Alice", embeddings: [
            [0.9, 0.1, 0], [1.0, 0, 0], [0.95, 0.05, 0],
        ])]
        let matches = SpeakerMatcher.match(speakers: speakers, against: profiles)
        #expect(matches[0].profile?.name == "Alice")
        #expect(matches[0].confidence > 0.9)
    }
}
