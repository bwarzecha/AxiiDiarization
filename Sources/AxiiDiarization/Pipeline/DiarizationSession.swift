// Streaming diarization session.
// Accumulates audio incrementally, processes new windows on each process() call,
// re-clusters all embeddings globally, matches against registered speakers,
// overrides pinned segments, and returns complete DiarizationResult.
//
// Thread-safe: fast ops (addAudio, pinSegments, etc.) lock-mutate-unlock in
// microseconds. Heavy ops (process, reprocess) snapshot state under lock, then
// compute without the lock so the caller's thread is never blocked.

import Foundation

// MARK: - Internal Types

/// Internal storage for a registered speaker. Conforms to SpeakerProfile
/// so it can be passed directly to SpeakerMatcher.
struct RegisteredSpeaker: SpeakerProfile {
    let id: String
    var embeddings: [[Float]]
}

/// A pinned time range assigned to a specific speaker.
struct PinnedSegment {
    let start: Double
    let end: Double
    let speakerID: String
}

// MARK: - Session

/// Streaming diarization session. Feed audio incrementally via addAudio(),
/// call process() to get updated results, and finalize() when done.
///
/// Supports speaker identity tracking: register known speakers, pin segments
/// to speakers, and get enriched embeddings back via the result.
///
/// Thread-safe: all public methods can be called from any thread.
public class DiarizationSession: @unchecked Sendable {
    let pipeline: any SessionPipeline
    private let lock = NSLock()

    // Accumulated state — all access must be under lock
    private(set) var audioBuffer = [Float]()
    private(set) var allChunks = [ChunkData]()
    private(set) var allEmbeddings = [[([Float])?]]()
    private(set) var allValid = [[Bool]]()
    private var nextWindowOffset = 0

    // Speaker identity tracking — all access must be under lock
    private(set) var registeredSpeakers = [RegisteredSpeaker]()
    private(set) var pinnedSegments = [PinnedSegment]()

    init(pipeline: any SessionPipeline, knownSpeakers: [RegisteredSpeaker] = []) {
        self.pipeline = pipeline
        self.registeredSpeakers = knownSpeakers
    }

    // MARK: - Public API

    /// Append audio samples (16kHz mono float32).
    public func addAudio(_ samples: [Float]) {
        lock.withLock {
            audioBuffer.append(contentsOf: samples)
        }
    }

    /// Register a known speaker for auto-matching.
    /// Copies id and embeddings into internal storage.
    public func registerSpeaker(_ profile: some SpeakerProfile) {
        lock.withLock {
            _registerSpeaker(profile)
        }
    }

    /// Pin segments to a registered speaker. If speaker not registered yet,
    /// auto-registers with current embeddings. Captures chunk embeddings
    /// from overlapping time ranges into the speaker's profile.
    ///
    /// This is fast (no re-clustering). The pin takes effect on the next
    /// `process()` or `reprocess()` call.
    public func pinSegments(
        _ segments: [(start: Double, end: Double)],
        toSpeaker profile: some SpeakerProfile
    ) {
        lock.withLock {
            // Auto-register if needed
            if !registeredSpeakers.contains(where: { $0.id == profile.id }) {
                _registerSpeaker(profile)
            }

            for seg in segments {
                pinnedSegments.removeAll { pinOverlaps($0, start: seg.start, end: seg.end) }
                pinnedSegments.append(PinnedSegment(
                    start: seg.start, end: seg.end, speakerID: profile.id
                ))
            }

            captureEmbeddings(for: profile.id, from: segments)
        }
    }

    /// Remove pins for the given time ranges. Segments revert to auto-detection
    /// on the next `process()` or `reprocess()` call.
    public func unpinSegments(_ segments: [(start: Double, end: Double)]) {
        lock.withLock {
            for seg in segments {
                pinnedSegments.removeAll { pinOverlaps($0, start: seg.start, end: seg.end) }
            }
        }
    }

    /// Process any new complete windows and return updated results.
    /// Returns empty result if not enough audio for a full window yet.
    public func process() -> DiarizationResult {
        let windowSamples = Int(pipeline.windowDuration * Double(sampleRate))

        // Snapshot inputs for CoreML compute
        let (audioSnapshot, offset) = lock.withLock {
            (audioBuffer, nextWindowOffset)
        }

        guard audioSnapshot.count >= windowSamples else {
            return DiarizationResult(segments: [], speakers: [])
        }

        // CoreML segmentation — seconds, no lock held
        let newChunks = pipeline.segmentChunksSortformer(
            audio: audioSnapshot, startOffset: offset
        )

        guard !newChunks.isEmpty else {
            let snapshot = lock.withLock { snapshotState() }
            return buildResult(from: snapshot)
        }

        // CoreML embedding extraction — seconds, no lock held
        let (newEmbs, newValid) = pipeline.extractChunkEmbeddings(
            audio: audioSnapshot, chunks: newChunks
        )

        // Write new data + snapshot for build — under lock
        let snapshot = lock.withLock { () -> StateSnapshot in
            let stepSamples = Int(pipeline.windowDuration * pipeline.stepRatio * Double(sampleRate))
            if let lastChunk = newChunks.last {
                nextWindowOffset = lastChunk.offsetSamples + stepSamples
            }
            allChunks.append(contentsOf: newChunks)
            allEmbeddings.append(contentsOf: newEmbs)
            allValid.append(contentsOf: newValid)
            return snapshotState()
        }

        return buildResult(from: snapshot)
    }

    /// Rebuild the current result without processing new audio.
    /// Re-clusters existing embeddings and applies current pins/matches.
    /// Use after pinning/unpinning when no new audio needs to be processed.
    public func reprocess() -> DiarizationResult {
        let snapshot = lock.withLock { snapshotState() }
        return buildResult(from: snapshot)
    }

    /// Process any remaining audio and return final results with enriched embeddings.
    public func finalize() -> DiarizationResult {
        process()
    }

    // MARK: - Snapshot

    /// Immutable snapshot of all state needed by buildResult.
    /// Must be called under lock.
    private struct StateSnapshot {
        let allChunks: [ChunkData]
        let allEmbeddings: [[([Float])?]]
        let allValid: [[Bool]]
        let audioSampleCount: Int
        let registeredSpeakers: [RegisteredSpeaker]
        let pinnedSegments: [PinnedSegment]
    }

    /// Take a snapshot of current state. Caller must hold the lock.
    /// Swift COW makes this O(1) — arrays share storage until mutated.
    private func snapshotState() -> StateSnapshot {
        StateSnapshot(
            allChunks: allChunks,
            allEmbeddings: allEmbeddings,
            allValid: allValid,
            audioSampleCount: audioBuffer.count,
            registeredSpeakers: registeredSpeakers,
            pinnedSegments: pinnedSegments
        )
    }

    // MARK: - Pure Result Building (no lock, no self mutation)

    /// Build a DiarizationResult from a state snapshot. Pure function —
    /// does not read or write self, safe to call without the lock.
    private func buildResult(from s: StateSnapshot) -> DiarizationResult {
        guard !s.allChunks.isEmpty else {
            return DiarizationResult(segments: [], speakers: [])
        }

        let duration = Double(s.audioSampleCount) / Double(sampleRate)
        let framesPerChunk = s.allChunks[0].probs.count
        let frameShift = pipeline.windowDuration / Double(framesPerChunk)

        // Re-cluster ALL accumulated embeddings
        let (hardClusters, numClusters, centroids) = pipeline.clusterEmbeddings(
            embeddings: s.allEmbeddings, valid: s.allValid
        )
        guard numClusters > 0 else {
            return DiarizationResult(segments: [], speakers: [])
        }

        let speakers = (0..<numClusters).map { k in
            Speaker(
                label: String(format: "SPEAKER_%02d", k),
                embedding: centroids[k]
            )
        }

        let speakerCount = pipeline.estimateSpeakerCount(
            chunks: s.allChunks, duration: duration, frameShift: frameShift
        )

        let rawSegments = pipeline.reconstruct(
            chunks: s.allChunks, hardClusters: hardClusters,
            speakers: speakers, speakerCount: speakerCount,
            duration: duration, framesPerChunk: framesPerChunk, frameShift: frameShift
        )

        let segments = Self.applyIdentification(
            rawSegments: rawSegments, speakers: speakers,
            registeredSpeakers: s.registeredSpeakers,
            pinnedSegments: s.pinnedSegments
        )

        var enriched = [String: [[Float]]]()
        for speaker in s.registeredSpeakers where !speaker.embeddings.isEmpty {
            enriched[speaker.id] = speaker.embeddings
        }

        return DiarizationResult(
            segments: segments, speakers: speakers, enrichedEmbeddings: enriched
        )
    }

    /// Match clusters against registered speakers, then override pinned segments.
    /// Static/pure — operates only on its parameters.
    private static func applyIdentification(
        rawSegments: [DiarizationSegment], speakers: [Speaker],
        registeredSpeakers: [RegisteredSpeaker],
        pinnedSegments: [PinnedSegment]
    ) -> [DiarizationSegment] {
        guard !registeredSpeakers.isEmpty else { return rawSegments }

        let matches = SpeakerMatcher.match(
            speakers: speakers, against: registeredSpeakers
        )

        var labelToID = [String: (speakerID: String, confidence: Float)]()
        for match in matches {
            if let profile = match.profile {
                labelToID[match.speaker.label] = (profile.id, match.confidence)
            }
        }

        return rawSegments.map { seg in
            if let pin = pinnedSegments.first(where: {
                seg.start < $0.end && seg.end > $0.start
            }) {
                return DiarizationSegment(
                    start: seg.start, end: seg.end,
                    speaker: seg.speaker,
                    identification: .pinned(speakerID: pin.speakerID)
                )
            }

            if let match = labelToID[seg.speaker.label] {
                return DiarizationSegment(
                    start: seg.start, end: seg.end,
                    speaker: seg.speaker,
                    identification: .autoMatched(
                        speakerID: match.speakerID, confidence: match.confidence
                    )
                )
            }

            return seg
        }
    }

    // MARK: - Internals (caller must hold lock)

    /// Register a speaker without acquiring the lock. Caller must hold lock.
    private func _registerSpeaker(_ profile: some SpeakerProfile) {
        if let idx = registeredSpeakers.firstIndex(where: { $0.id == profile.id }) {
            for emb in profile.embeddings where !emb.isEmpty {
                registeredSpeakers[idx].embeddings.append(emb)
            }
        } else {
            registeredSpeakers.append(RegisteredSpeaker(
                id: profile.id, embeddings: profile.embeddings
            ))
        }
    }

    /// Capture chunk embeddings that overlap the given time ranges
    /// and add them to the registered speaker's internal profile.
    /// Only captures the local speaker most active in the overlap region.
    /// Caller must hold lock.
    private func captureEmbeddings(
        for speakerID: String, from segments: [(start: Double, end: Double)]
    ) {
        guard let idx = registeredSpeakers.firstIndex(where: { $0.id == speakerID })
        else { return }

        let windowSamples = Int(pipeline.windowDuration * Double(sampleRate))
        let framesPerChunk = allChunks.first?.binarized.count ?? 0
        guard framesPerChunk > 0 else { return }
        let frameShift = pipeline.windowDuration / Double(framesPerChunk)

        for (chunkIdx, chunk) in allChunks.enumerated() {
            let chunkStart = Double(chunk.offsetSamples) / Double(sampleRate)
            let chunkEnd = Double(chunk.offsetSamples + windowSamples) / Double(sampleRate)
            let chunkFrames = chunk.binarized.count

            for seg in segments {
                guard chunkStart < seg.end && chunkEnd > seg.start else { continue }

                let overlapStart = max(seg.start, chunkStart)
                let overlapEnd = min(seg.end, chunkEnd)
                let frameStart = max(0, Int((overlapStart - chunkStart) / frameShift))
                let frameEnd = min(chunkFrames, Int((overlapEnd - chunkStart) / frameShift) + 1)
                guard frameStart < frameEnd else { break }

                var bestSpeaker = -1
                var bestCount = 0
                for s in 0..<pipeline.numLocalSpeakers {
                    guard allValid[chunkIdx][s] else { continue }
                    var count = 0
                    for f in frameStart..<frameEnd {
                        if chunk.binarized[f][s] > 0.5 { count += 1 }
                    }
                    if count > bestCount {
                        bestCount = count
                        bestSpeaker = s
                    }
                }

                if bestSpeaker >= 0, let emb = allEmbeddings[chunkIdx][bestSpeaker] {
                    registeredSpeakers[idx].embeddings.append(emb)
                }
                break
            }
        }
    }

    // MARK: - Helpers

    private func pinOverlaps(_ pin: PinnedSegment, start: Double, end: Double) -> Bool {
        pin.start < end && pin.end > start
    }
}

// MARK: - Pipeline Extension

extension DiarizationPipeline {
    /// Create a streaming diarization session.
    public func createSession() -> DiarizationSession {
        DiarizationSession(pipeline: self)
    }

    /// Create a streaming diarization session with pre-loaded known speakers.
    public func createSession(knownSpeakers: [some SpeakerProfile]) -> DiarizationSession {
        let registered = knownSpeakers.map {
            RegisteredSpeaker(id: $0.id, embeddings: $0.embeddings)
        }
        return DiarizationSession(pipeline: self, knownSpeakers: registered)
    }
}
