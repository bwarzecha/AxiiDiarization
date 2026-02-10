// Full speaker diarization pipeline.
// Sliding window segmentation -> embedding extraction -> clustering -> reconstruction.
// Supports both PyanNet (MLX) and Sortformer (CoreML) segmentation backends.

import MLX
import MLXNN
import Foundation

// MARK: - Public Types

/// A detected speaker with their voice embedding.
public struct Speaker: Sendable, Codable, Hashable {
    /// Generic label: "SPEAKER_00", "SPEAKER_01", etc.
    public let label: String
    /// 256-dim centroid embedding, L2-normalized.
    public let embedding: [Float]
}

/// A single speaker segment. Always exactly one speaker.
public struct DiarizationSegment: Sendable {
    public let start: Double
    public let end: Double
    public let speaker: Speaker
}

/// Complete diarization output.
public struct DiarizationResult: Sendable {
    /// Segments in chronological order.
    public let segments: [DiarizationSegment]
    /// One per detected speaker (unique, same order as SPEAKER_00, SPEAKER_01, ...).
    public let speakers: [Speaker]
}

// MARK: - Internal Types

struct ChunkData {
    let offsetSamples: Int
    let probs: [[Float]]       // (numFrames, numLocalSpeakers) speaker probabilities
    let binarized: [[Float]]   // (numFrames, numLocalSpeakers) binary activations
}

// MARK: - Constants

let sampleRate = 16000
let clusteringThreshold: Float = 0.5
let minActiveRatio: Float = 0.2
let minSegmentDuration: Double = 0.1
let sigmoidThreshold: Float = 0.5

/// Post-ResNet time dimension: 3 stride-2 Conv2d layers each halve time.
func postConvTime(_ t: Int) -> Int {
    var t = t
    for _ in 0..<3 { t = (t - 1) / 2 + 1 }
    return t
}

// MARK: - Pipeline

public class DiarizationPipeline {
    // Segmentation backend (one or the other)
    let pyannetModel: PyanNet?
    let sortformerModel: SortformerSegmentation?

    let embModelMLX: ResNet34Embedding?
    let embModelCoreML: ResNet34CoreML?
    public var verbose: Bool = false

    // Pipeline parameters (differ by backend)
    let numLocalSpeakers: Int
    let windowDuration: Double
    let stepRatio: Double

    /// PyanNet pipeline (MLX segmentation + MLX embeddings)
    public init(segWeightsPath: String, embWeightsPath: String) throws {
        self.numLocalSpeakers = 3
        self.windowDuration = 10.0
        self.stepRatio = 0.1
        self.sortformerModel = nil
        self.embModelCoreML = nil

        let segModel = PyanNet()
        self.pyannetModel = segModel
        let embModel = ResNet34Embedding()
        self.embModelMLX = embModel
        try WeightLoader.load(path: segWeightsPath, into: segModel)
        try WeightLoader.load(path: embWeightsPath, into: embModel)

        segModel.train(false)
        embModel.train(false)
        Memory.cacheLimit = 4 * 1024 * 1024 * 1024
        segModel.sincnet.sincfb.precomputeFilters()
    }

    /// Sortformer pipeline (CoreML segmentation, MLX or CoreML embeddings)
    public init(
        sortformerModelPath: String,
        embWeightsPath: String? = nil,
        embModelPath: String? = nil,
        windowDuration: Double = 30.0
    ) throws {
        self.numLocalSpeakers = SortformerSegmentation.numSpeakers
        self.windowDuration = windowDuration
        self.stepRatio = 0.5
        self.pyannetModel = nil

        self.sortformerModel = try SortformerSegmentation(modelPath: sortformerModelPath)

        if let coremlPath = embModelPath {
            self.embModelCoreML = try ResNet34CoreML(modelPath: coremlPath)
            self.embModelMLX = nil
        } else if let mlxPath = embWeightsPath {
            let embModel = ResNet34Embedding()
            try WeightLoader.load(path: mlxPath, into: embModel)
            embModel.train(false)
            self.embModelMLX = embModel
            self.embModelCoreML = nil
        } else {
            throw PipelineError.noEmbeddingModel
        }
    }

    func log(_ message: String) {
        if verbose { print("[DEBUG] \(message)") }
    }

    public func run(audio: [Float]) -> DiarizationResult {
        let duration = Double(audio.count) / Double(sampleRate)

        // Step 1: Per-chunk segmentation
        let chunks: [ChunkData]
        if sortformerModel != nil {
            chunks = segmentChunksSortformer(audio: audio)
        } else {
            chunks = segmentChunksPyanNet(audio: audio)
        }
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

        let labels = Clustering.cluster(
            embeddings: validEmbs, threshold: clusteringThreshold
        )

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

enum PipelineError: Error, LocalizedError {
    case noEmbeddingModel

    var errorDescription: String? {
        switch self {
        case .noEmbeddingModel:
            return "Either embWeightsPath or embModelPath must be provided"
        }
    }
}
