// Streaming diarization session.
// Accumulates audio incrementally, processes new windows on each process() call,
// re-clusters all embeddings globally, and returns complete DiarizationResult.

import Foundation

/// Streaming diarization session. Feed audio incrementally via addAudio(),
/// call process() to get updated results, and finalize() when done.
public class DiarizationSession: @unchecked Sendable {
    let pipeline: DiarizationPipeline

    // Accumulated state
    private var audioBuffer = [Float]()
    private var allChunks = [ChunkData]()
    private var allEmbeddings = [[([Float])?]]()
    private var allValid = [[Bool]]()
    private var nextWindowOffset = 0  // sample offset for next segmentation window

    init(pipeline: DiarizationPipeline) {
        self.pipeline = pipeline
    }

    /// Append audio samples (16kHz mono float32).
    public func addAudio(_ samples: [Float]) {
        audioBuffer.append(contentsOf: samples)
    }

    /// Process any new complete windows and return updated results.
    /// Returns empty result if not enough audio for a full window yet.
    public func process() -> DiarizationResult {
        let windowSamples = Int(pipeline.windowDuration * Double(sampleRate))

        // Not enough audio for even one window
        guard audioBuffer.count >= windowSamples else {
            return DiarizationResult(segments: [], speakers: [])
        }

        // Segment new windows only
        let newChunks: [ChunkData]
        if pipeline.sortformerModel != nil {
            newChunks = pipeline.segmentChunksSortformer(
                audio: audioBuffer, startOffset: nextWindowOffset
            )
        } else {
            newChunks = pipeline.segmentChunksPyanNet(
                audio: audioBuffer, startOffset: nextWindowOffset
            )
        }

        guard !newChunks.isEmpty else {
            return buildCurrentResult()
        }

        // Update next window offset: advance past the last new window
        let stepSamples = Int(pipeline.windowDuration * pipeline.stepRatio * Double(sampleRate))
        if let lastChunk = newChunks.last {
            nextWindowOffset = lastChunk.offsetSamples + stepSamples
        }

        // Extract embeddings for new chunks only
        let (newEmbs, newValid) = pipeline.extractChunkEmbeddings(
            audio: audioBuffer, chunks: newChunks
        )

        // Accumulate
        allChunks.append(contentsOf: newChunks)
        allEmbeddings.append(contentsOf: newEmbs)
        allValid.append(contentsOf: newValid)

        return buildCurrentResult()
    }

    /// Process any remaining audio (including partial windows) and return final results.
    public func finalize() -> DiarizationResult {
        // Process any remaining complete windows first
        let result = process()
        // For now, finalize just returns the last process() result.
        // Partial trailing windows are discarded (same as batch pipeline).
        return result
    }

    // MARK: - Internal

    private func buildCurrentResult() -> DiarizationResult {
        guard !allChunks.isEmpty else {
            return DiarizationResult(segments: [], speakers: [])
        }

        let duration = Double(audioBuffer.count) / Double(sampleRate)
        let framesPerChunk = allChunks[0].probs.count
        let frameShift = pipeline.windowDuration / Double(framesPerChunk)

        // Re-cluster ALL accumulated embeddings
        let (hardClusters, numClusters, centroids) = pipeline.clusterEmbeddings(
            embeddings: allEmbeddings, valid: allValid
        )
        guard numClusters > 0 else {
            return DiarizationResult(segments: [], speakers: [])
        }

        // Build Speaker objects
        let speakers = (0..<numClusters).map { k in
            Speaker(
                label: String(format: "SPEAKER_%02d", k),
                embedding: centroids[k]
            )
        }

        // Speaker count estimation over all chunks
        let speakerCount = pipeline.estimateSpeakerCount(
            chunks: allChunks, duration: duration, frameShift: frameShift
        )

        // Reconstruct ALL segments from all chunks
        let segments = pipeline.reconstruct(
            chunks: allChunks, hardClusters: hardClusters,
            speakers: speakers, speakerCount: speakerCount,
            duration: duration, framesPerChunk: framesPerChunk, frameShift: frameShift
        )

        return DiarizationResult(segments: segments, speakers: speakers)
    }
}

// MARK: - Pipeline Extension

extension DiarizationPipeline {
    /// Create a streaming diarization session.
    public func createSession() -> DiarizationSession {
        DiarizationSession(pipeline: self)
    }
}
