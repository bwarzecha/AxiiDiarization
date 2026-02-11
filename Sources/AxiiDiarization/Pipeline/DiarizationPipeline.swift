// Full speaker diarization pipeline.
// Sliding window segmentation -> embedding extraction -> clustering -> reconstruction.
// Uses Sortformer (CoreML) segmentation + ResNet34 (CoreML) embeddings.

import Foundation

// MARK: - Public Types

/// A detected speaker with their voice embedding.
public struct Speaker: Sendable, Codable, Hashable {
    /// Generic label: "SPEAKER_00", "SPEAKER_01", etc.
    public let label: String
    /// 256-dim centroid embedding, L2-normalized.
    public let embedding: [Float]
}

/// How a segment's speaker was identified.
public enum SpeakerIdentification: Sendable {
    /// Clustering only, no registered speaker matched.
    case unknown
    /// Cluster centroid matched a registered speaker's embeddings.
    case autoMatched(speakerID: String, confidence: Float)
    /// User confirmed — pinned by time range, sacred.
    case pinned(speakerID: String)
}

/// A single speaker segment. Always exactly one speaker.
public struct DiarizationSegment: Sendable {
    public let start: Double
    public let end: Double
    public let speaker: Speaker
    public let identification: SpeakerIdentification

    public init(start: Double, end: Double, speaker: Speaker, identification: SpeakerIdentification = .unknown) {
        self.start = start
        self.end = end
        self.speaker = speaker
        self.identification = identification
    }
}

/// Complete diarization output.
public struct DiarizationResult: Sendable {
    /// Segments in chronological order.
    public let segments: [DiarizationSegment]
    /// One per detected speaker (unique, same order as SPEAKER_00, SPEAKER_01, ...).
    public let speakers: [Speaker]

    /// Enriched embeddings for registered speakers, keyed by profile ID.
    internal let _enrichedEmbeddings: [String: [[Float]]]

    /// Get enriched embeddings for a registered speaker.
    /// Returns nil if speaker wasn't registered or has no embeddings yet.
    public func enrichedEmbeddings(for profile: some SpeakerProfile) -> [[Float]]? {
        _enrichedEmbeddings[profile.id]
    }

    public init(segments: [DiarizationSegment], speakers: [Speaker], enrichedEmbeddings: [String: [[Float]]] = [:]) {
        self.segments = segments
        self.speakers = speakers
        self._enrichedEmbeddings = enrichedEmbeddings
    }
}

// MARK: - Internal Types

struct ChunkData {
    let offsetSamples: Int
    let probs: [[Float]]       // (numFrames, numLocalSpeakers) speaker probabilities
    let binarized: [[Float]]   // (numFrames, numLocalSpeakers) binary activations
}

// MARK: - Constants

let sampleRate = 16000
let minSegmentDuration: Double = 0.1
let sigmoidThreshold: Float = 0.5

// MARK: - Pipeline Interface (internal, for testability)

/// Abstraction over the pipeline methods used by DiarizationSession.
/// DiarizationPipeline conforms; tests can provide a mock.
protocol SessionPipeline: AnyObject {
    var windowDuration: Double { get }
    var stepRatio: Double { get }
    var numLocalSpeakers: Int { get }

    func segmentChunksSortformer(audio: [Float], startOffset: Int) -> [ChunkData]
    func extractChunkEmbeddings(audio: [Float], chunks: [ChunkData]) -> ([[([Float])?]], [[Bool]])
    func clusterEmbeddings(
        embeddings: [[([Float])?]], valid: [[Bool]]
    ) -> (hardClusters: [[Int]], numClusters: Int, centroids: [[Float]])
    func estimateSpeakerCount(chunks: [ChunkData], duration: Double, frameShift: Double) -> [Int]
    func reconstruct(
        chunks: [ChunkData], hardClusters: [[Int]],
        speakers: [Speaker], speakerCount: [Int],
        duration: Double, framesPerChunk: Int, frameShift: Double
    ) -> [DiarizationSegment]
}

// MARK: - Pipeline

public class DiarizationPipeline {
    let sortformerModel: SortformerSegmentation
    let embModel: ResNet34CoreML
    public var verbose: Bool = false

    let numLocalSpeakers: Int
    let windowDuration: Double
    let stepRatio: Double

    // Tunable parameters (exposed via CLI for sweep)
    let clusteringThreshold: Float
    let minActiveRatio: Float
    let minEmbPadding: Double
    let minClusterSize: Int

    /// Sortformer pipeline (CoreML segmentation + CoreML embeddings)
    public init(
        sortformerModelPath: String,
        embModelPath: String,
        windowDuration: Double = 30.0,
        clusteringThreshold: Float = 0.5,
        minActiveRatio: Float = 0.05,
        minEmbPadding: Double = 0.5,
        minClusterSize: Int = 1
    ) throws {
        self.numLocalSpeakers = SortformerSegmentation.numSpeakers
        self.windowDuration = windowDuration
        self.stepRatio = 0.5
        self.clusteringThreshold = clusteringThreshold
        self.minActiveRatio = minActiveRatio
        self.minEmbPadding = minEmbPadding
        self.minClusterSize = minClusterSize
        self.sortformerModel = try SortformerSegmentation(modelPath: sortformerModelPath)
        self.embModel = try ResNet34CoreML(modelPath: embModelPath)
    }

    func log(_ message: String) {
        if verbose { print("[DEBUG] \(message)") }
    }

    public func run(audio: [Float]) -> DiarizationResult {
        let duration = Double(audio.count) / Double(sampleRate)

        // Step 1: Per-chunk segmentation
        let chunks = segmentChunksSortformer(audio: audio)
        guard let first = chunks.first else {
            return DiarizationResult(segments: [], speakers: [])
        }

        let framesPerChunk = first.probs.count
        let frameShift = windowDuration / Double(framesPerChunk)
        log("Step 1: \(chunks.count) chunks, \(framesPerChunk) frames/chunk, frameShift=\(String(format: "%.4f", frameShift))s")

        if verbose {
            for (i, chunk) in chunks.enumerated() {
                let meanAct = (0..<numLocalSpeakers).map { s in
                    chunk.binarized.map { $0[s] }.reduce(0, +) / Float(chunk.binarized.count)
                }
                let activeCount = meanAct.filter { $0 >= minActiveRatio }.count
                let timeS = String(format: "%.1f", Double(chunk.offsetSamples) / Double(sampleRate))
                let actStr = meanAct.map { String(format: "%.2f", $0) }.joined(separator: ",")
                log("  c[\(i)] t=\(timeS)s act=[\(actStr)] nActive=\(activeCount)")
            }
        }

        // Step 2: Speaker count estimation
        let speakerCount = estimateSpeakerCount(
            chunks: chunks, duration: duration, frameShift: frameShift
        )
        if verbose {
            var hist = [Int: Int]()
            for c in speakerCount { hist[c, default: 0] += 1 }
            let histStr = hist.sorted(by: { $0.key < $1.key }).map { "\($0.key):\($0.value)" }.joined(separator: " ")
            log("Step 2: speakerCount histogram: \(histStr) (totalFrames=\(speakerCount.count))")
        }

        // Step 3: Per-chunk per-speaker embeddings
        let (embeddings, valid) = extractChunkEmbeddings(audio: audio, chunks: chunks)
        if verbose {
            let totalValid = valid.flatMap { $0 }.filter { $0 }.count
            log("Step 3: \(totalValid) valid embeddings from \(chunks.count) chunks")
        }

        // Step 4: Cluster -> local-to-global mapping
        let (hardClusters, numClusters, centroids) = clusterEmbeddings(
            embeddings: embeddings, valid: valid
        )
        if verbose {
            var labelCounts = [Int: Int]()
            for row in hardClusters { for l in row where l >= 0 { labelCounts[l, default: 0] += 1 } }
            let labelStr = labelCounts.sorted(by: { $0.key < $1.key }).map { "c\($0.key):\($0.value)" }.joined(separator: " ")
            log("Step 4: \(numClusters) clusters, labels: \(labelStr)")
        }
        guard numClusters > 0 else {
            return DiarizationResult(segments: [], speakers: [])
        }

        // Build Speaker objects from centroids
        let speakers = (0..<numClusters).map { k in
            Speaker(
                label: String(format: "SPEAKER_%02d", k),
                embedding: centroids[k]
            )
        }

        // Step 5: Reconstruct
        let segments = reconstruct(
            chunks: chunks, hardClusters: hardClusters,
            speakers: speakers, speakerCount: speakerCount,
            duration: duration, framesPerChunk: framesPerChunk, frameShift: frameShift
        )
        log("Step 5: \(segments.count) final segments")
        return DiarizationResult(segments: segments, speakers: speakers)
    }

    // MARK: - Clustering

    /// Returns (hardClusters, numClusters, L2-normalized centroids per cluster).
    func clusterEmbeddings(
        embeddings: [[([Float])?]], valid: [[Bool]]
    ) -> (hardClusters: [[Int]], numClusters: Int, centroids: [[Float]]) {
        let nChunks = valid.count
        var hardClusters = [[Int]](
            repeating: [Int](repeating: -1, count: numLocalSpeakers), count: nChunks
        )

        var validIndices = [(Int, Int)]()
        var validEmbs = [[Float]]()
        for c in 0..<nChunks {
            for s in 0..<numLocalSpeakers {
                if valid[c][s], let emb = embeddings[c][s] {
                    validIndices.append((c, s))
                    validEmbs.append(emb)
                }
            }
        }

        guard validEmbs.count > 1 else {
            if validEmbs.count == 1 {
                let (c, s) = validIndices[0]
                hardClusters[c][s] = 0
                // Single embedding is its own centroid, L2-normalize it
                let emb = validEmbs[0]
                let norm = sqrt(emb.reduce(0) { $0 + $1 * $1 })
                let scale = max(norm, Float(1e-8))
                return (hardClusters, 1, [emb.map { $0 / scale }])
            }
            return (hardClusters, 0, [])
        }

        var labels = Clustering.cluster(
            embeddings: validEmbs, threshold: clusteringThreshold
        )

        // Absorb small clusters into nearest large cluster
        if minClusterSize > 1 {
            let rawNumClusters = (labels.max() ?? -1) + 1
            let dim = validEmbs[0].count

            // Count and compute centroids per cluster
            var clusterCounts = [Int](repeating: 0, count: rawNumClusters)
            var clusterCentroids = [[Float]](
                repeating: [Float](repeating: 0, count: dim), count: rawNumClusters
            )
            for (emb, label) in zip(validEmbs, labels) {
                clusterCounts[label] += 1
                for d in 0..<dim { clusterCentroids[label][d] += emb[d] }
            }
            for k in 0..<rawNumClusters {
                let c = max(Float(clusterCounts[k]), 1.0)
                for d in 0..<dim { clusterCentroids[k][d] /= c }
            }

            // L2-normalize centroids for cosine similarity
            let normedCentroids = clusterCentroids.map { vec -> [Float] in
                let norm = sqrt(vec.reduce(0) { $0 + $1 * $1 })
                let scale = max(norm, Float(1e-8))
                return vec.map { $0 / scale }
            }

            // Map small clusters to nearest large cluster
            let large = (0..<rawNumClusters).filter { clusterCounts[$0] >= minClusterSize }
            if !large.isEmpty {
                var remap = Array(0..<rawNumClusters)
                for k in 0..<rawNumClusters where clusterCounts[k] < minClusterSize {
                    var bestK = large[0]
                    var bestSim: Float = -.greatestFiniteMagnitude
                    for l in large {
                        var sim: Float = 0
                        for d in 0..<dim { sim += normedCentroids[k][d] * normedCentroids[l][d] }
                        if sim > bestSim { bestSim = sim; bestK = l }
                    }
                    remap[k] = bestK
                }

                // Relabel and compact to contiguous IDs
                for i in 0..<labels.count { labels[i] = remap[labels[i]] }
                var compactMap = [Int: Int]()
                var nextID = 0
                for i in 0..<labels.count {
                    if compactMap[labels[i]] == nil {
                        compactMap[labels[i]] = nextID
                        nextID += 1
                    }
                    labels[i] = compactMap[labels[i]]!
                }
            }
        }

        for (idx, (c, s)) in validIndices.enumerated() {
            hardClusters[c][s] = labels[idx]
        }

        let numClusters = (labels.max() ?? -1) + 1
        var centroids = [[Float]]()

        if numClusters > 0 {
            let dim = validEmbs[0].count
            // Mean centroids (unnormalized) used for nearest-neighbor assignment
            var meanCentroids = [[Float]](repeating: [Float](repeating: 0, count: dim), count: numClusters)
            var counts = [Int](repeating: 0, count: numClusters)
            for (emb, label) in zip(validEmbs, labels) {
                for d in 0..<dim { meanCentroids[label][d] += emb[d] }
                counts[label] += 1
            }
            for k in 0..<numClusters {
                let c = max(Float(counts[k]), 1.0)
                for d in 0..<dim { meanCentroids[k][d] /= c }
            }

            // Nearest-neighbor assignment for unmatched embeddings (using mean centroids)
            for c in 0..<nChunks {
                for s in 0..<numLocalSpeakers {
                    if hardClusters[c][s] == -1, let emb = embeddings[c][s] {
                        let norm = sqrt(emb.reduce(0) { $0 + $1 * $1 })
                        let scale = max(norm, Float(1e-8))
                        let normedEmb = emb.map { $0 / scale }
                        var bestK = 0
                        var bestDist: Float = .greatestFiniteMagnitude
                        for k in 0..<numClusters {
                            var sim: Float = 0
                            for d in 0..<dim { sim += meanCentroids[k][d] * normedEmb[d] }
                            let dist = 1.0 - sim
                            if dist < bestDist { bestDist = dist; bestK = k }
                        }
                        hardClusters[c][s] = bestK
                    }
                }
            }

            // L2-normalize centroids for output (Speaker embeddings)
            centroids = meanCentroids
            for k in 0..<numClusters {
                let norm = sqrt(centroids[k].reduce(0) { $0 + $1 * $1 })
                let scale = max(norm, Float(1e-8))
                for d in 0..<dim { centroids[k][d] /= scale }
            }
        }

        return (hardClusters, numClusters, centroids)
    }

    // MARK: - Reconstruction

    func reconstruct(
        chunks: [ChunkData], hardClusters: [[Int]],
        speakers: [Speaker], speakerCount: [Int],
        duration: Double, framesPerChunk: Int, frameShift: Double
    ) -> [DiarizationSegment] {
        let numClusters = speakers.count
        let totalFrames = speakerCount.count

        var globalSum = [[Double]](
            repeating: [Double](repeating: 0, count: numClusters), count: totalFrames
        )
        var globalCount = [Double](repeating: 0, count: totalFrames)

        for (ci, chunk) in chunks.enumerated() {
            let frameOffset = Int((Double(chunk.offsetSamples) / Double(sampleRate) / frameShift).rounded())
            let chunkFrames = chunk.probs.count
            var chunkGlobal = [[Double]](
                repeating: [Double](repeating: 0, count: numClusters), count: chunkFrames
            )
            for s in 0..<numLocalSpeakers {
                let k = hardClusters[ci][s]
                guard k >= 0 else { continue }
                for f in 0..<chunkFrames {
                    chunkGlobal[f][k] = max(chunkGlobal[f][k], Double(chunk.probs[f][s]))
                }
            }

            for f in 0..<chunkFrames {
                let globalIdx = frameOffset + f
                guard globalIdx < totalFrames else { break }
                for k in 0..<numClusters {
                    globalSum[globalIdx][k] += chunkGlobal[f][k]
                }
                globalCount[globalIdx] += 1
            }
        }

        for t in 0..<totalFrames where globalCount[t] > 0 {
            for k in 0..<numClusters {
                globalSum[t][k] /= globalCount[t]
            }
        }

        var activations = [[Double]](
            repeating: [Double](repeating: 0, count: numClusters), count: totalFrames
        )
        for t in 0..<totalFrames {
            let k = min(speakerCount[t], numClusters)
            guard k > 0 else { continue }
            let sorted = (0..<numClusters).sorted { globalSum[t][$0] > globalSum[t][$1] }
            for i in 0..<k {
                let spk = sorted[i]
                if globalSum[t][spk] > 0.1 {
                    activations[t][spk] = 1.0
                }
            }
        }

        return Self.activationsToSegments(
            activations: activations, speakers: speakers,
            frameShift: frameShift, duration: duration
        )
    }
}

// MARK: - SessionPipeline Conformance

extension DiarizationPipeline: SessionPipeline {}

