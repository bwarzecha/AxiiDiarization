// Speaker matching: protocol for profiles, matching algorithm, embedding math utilities.
// The library provides the protocol and pure functions; apps define concrete profile types.

import Foundation

// MARK: - Protocol

/// Minimal requirement for a speaker profile: identity + voice embeddings.
/// Apps define their own concrete type (struct, CoreData entity, etc.)
/// and conform to this protocol. The library only needs id + embeddings.
/// Display name, metadata, etc. are app-owned concerns.
public protocol SpeakerProfile: Sendable {
    /// App-owned unique identifier. Any format: UUID string, database ID, URL path.
    var id: String { get }
    var embeddings: [[Float]] { get }
}

// MARK: - Match Result

/// Result of matching a diarization speaker against a known profile.
/// Generic over the app's profile type — no casting needed.
public struct SpeakerMatch<Profile: SpeakerProfile>: Sendable {
    /// The diarization speaker that was matched.
    public let speaker: Speaker
    /// Matched profile, nil if no profile exceeded the threshold.
    public let profile: Profile?
    /// Cosine similarity (0-1). 0 if unmatched.
    public let confidence: Float
}

// MARK: - Matcher

/// Matching algorithm + embedding math utilities.
/// All methods are static — no state, no configuration, just pure functions.
public enum SpeakerMatcher {

    /// Match each speaker against provided profiles.
    ///
    /// Returns one `SpeakerMatch` per speaker, sorted by confidence (highest first).
    /// Uses greedy assignment: each profile matched to at most one speaker.
    ///
    /// - Parameters:
    ///   - speakers: Detected speakers from diarization (with embeddings).
    ///   - profiles: Known speaker profiles to match against.
    ///   - threshold: Minimum cosine similarity to consider a match (default 0.25).
    /// - Returns: One match per speaker with confidence and optional matched profile.
    public static func match<P: SpeakerProfile>(
        speakers: [Speaker],
        against profiles: [P],
        threshold: Float = 0.25
    ) -> [SpeakerMatch<P>] {
        guard !speakers.isEmpty else { return [] }
        guard !profiles.isEmpty else {
            return speakers.map { SpeakerMatch(speaker: $0, profile: nil, confidence: 0) }
        }

        // Compute profile centroids
        let profileCentroids = profiles.map { centroid(from: $0.embeddings) }

        // Build similarity matrix: speakers x profiles
        var similarities = [(speakerIdx: Int, profileIdx: Int, similarity: Float)]()
        for (si, speaker) in speakers.enumerated() {
            let speakerEmb = l2Normalize(speaker.embedding)
            for (pi, profileCentroid) in profileCentroids.enumerated() {
                let sim = cosineSimilarity(speakerEmb, profileCentroid)
                if sim >= threshold {
                    similarities.append((si, pi, sim))
                }
            }
        }

        // Greedy assignment: highest similarity first, no duplicate assignments
        similarities.sort { $0.similarity > $1.similarity }
        var matchedSpeakers = Set<Int>()
        var matchedProfiles = Set<Int>()
        var results = [Int: (profile: P, confidence: Float)]()

        for entry in similarities {
            guard !matchedSpeakers.contains(entry.speakerIdx),
                  !matchedProfiles.contains(entry.profileIdx) else { continue }
            matchedSpeakers.insert(entry.speakerIdx)
            matchedProfiles.insert(entry.profileIdx)
            results[entry.speakerIdx] = (profiles[entry.profileIdx], entry.similarity)
        }

        // Build output: one match per speaker, sorted by confidence descending
        var matches = speakers.enumerated().map { (i, speaker) -> SpeakerMatch<P> in
            if let match = results[i] {
                return SpeakerMatch(speaker: speaker, profile: match.profile, confidence: match.confidence)
            } else {
                return SpeakerMatch(speaker: speaker, profile: nil, confidence: 0)
            }
        }
        matches.sort { $0.confidence > $1.confidence }
        return matches
    }

    // MARK: - Embedding Utilities

    /// Cosine similarity between two embedding vectors.
    /// Returns value in [-1, 1], higher means more similar.
    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var dot: Float = 0
        var normA: Float = 0
        var normB: Float = 0
        for i in 0..<a.count {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        let denom = sqrt(normA) * sqrt(normB)
        return denom > 1e-8 ? dot / denom : 0
    }

    /// L2-normalize an embedding vector. Returns a new normalized vector.
    public static func l2Normalize(_ embedding: [Float]) -> [Float] {
        let norm = sqrt(embedding.reduce(0) { $0 + $1 * $1 })
        guard norm > 1e-8 else { return embedding }
        return embedding.map { $0 / norm }
    }

    /// Compute centroid (L2-normalized mean) from multiple embeddings.
    /// Returns zero vector if embeddings is empty.
    public static func centroid(from embeddings: [[Float]]) -> [Float] {
        guard let first = embeddings.first else { return [] }
        let dim = first.count
        guard dim > 0 else { return [] }

        var mean = [Float](repeating: 0, count: dim)
        for emb in embeddings {
            for d in 0..<dim { mean[d] += emb[d] }
        }
        let scale = 1.0 / Float(embeddings.count)
        for d in 0..<dim { mean[d] *= scale }

        return l2Normalize(mean)
    }
}
