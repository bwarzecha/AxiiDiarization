// Full speaker diarization pipeline.
// Sliding window segmentation -> embedding extraction -> clustering -> reconstruction.

import MLX
import MLXNN
import Foundation

// MARK: - Types

public struct DiarizationSegment: Sendable {
    public let start: Double
    public let end: Double
    public let speaker: String
}

struct ChunkData {
    let offsetSamples: Int
    let probs: [[Float]]       // (numFrames, 3) speaker probabilities
    let binarized: [[Float]]   // (numFrames, 3) binary activations
}

// MARK: - Constants

private let numLocalSpeakers = 3
private let windowDuration: Double = 10.0
private let stepRatio: Double = 0.1
private let sampleRate = 16000
private let clusteringThreshold: Float = 0.5
private let minActiveRatio: Float = 0.2
private let minSegmentDuration: Double = 0.1

/// Post-ResNet time dimension: 3 stride-2 Conv2d layers each halve time.
private func postConvTime(_ t: Int) -> Int {
    var t = t
    for _ in 0..<3 { t = (t - 1) / 2 + 1 }
    return t
}

// MARK: - Pipeline

public class DiarizationPipeline {
    let segModel: PyanNet
    let embModel: ResNet34Embedding
    public var verbose: Bool = false

    public init(segWeightsPath: String, embWeightsPath: String) throws {
        self.segModel = PyanNet()
        self.embModel = ResNet34Embedding()
        try WeightLoader.load(path: segWeightsPath, into: segModel)
        try WeightLoader.load(path: embWeightsPath, into: embModel)

        // Inference mode: use stored running stats in BatchNorm
        segModel.train(false)
        embModel.train(false)

        // Cap Metal buffer cache to avoid unbounded growth (default = 1.5x system RAM)
        Memory.cacheLimit = 4 * 1024 * 1024 * 1024  // 4 GB

        // Precompute sinc filters now that weights are loaded
        segModel.sincnet.sincfb.precomputeFilters()

    }

    func log(_ message: String) {
        if verbose { print("[DEBUG] \(message)") }
    }

    public func run(audio: [Float]) -> [DiarizationSegment] {
        let duration = Double(audio.count) / Double(sampleRate)

        // Step 1: Per-chunk segmentation
        let chunks = segmentChunks(audio: audio)
        guard let first = chunks.first else { return [] }

        let framesPerChunk = first.probs.count
        let frameShift = windowDuration / Double(framesPerChunk)
        log("Step 1: \(chunks.count) chunks, \(framesPerChunk) frames/chunk, frameShift=\(String(format: "%.4f", frameShift))s")

        // Log per-chunk speaker activity summary
        if verbose {
            for (i, chunk) in chunks.enumerated() {
                let meanAct = (0..<numLocalSpeakers).map { s in
                    chunk.binarized.map { $0[s] }.reduce(0, +) / Float(chunk.binarized.count)
                }
                let maxAct = meanAct.max() ?? 0
                let activeCount = meanAct.filter { $0 >= minActiveRatio }.count
                let timeS = String(format: "%.1f", Double(chunk.offsetSamples) / Double(sampleRate))
                // Show all chunks - concise one-line format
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
        let (hardClusters, numClusters) = clusterEmbeddings(
            embeddings: embeddings, valid: valid
        )
        if verbose {
            var labelCounts = [Int: Int]()
            for row in hardClusters { for l in row where l >= 0 { labelCounts[l, default: 0] += 1 } }
            let labelStr = labelCounts.sorted(by: { $0.key < $1.key }).map { "c\($0.key):\($0.value)" }.joined(separator: " ")
            log("Step 4: \(numClusters) clusters, labels: \(labelStr)")
        }
        guard numClusters > 0 else { return [] }

        // Step 5: Reconstruct
        let segments = reconstruct(
            chunks: chunks, hardClusters: hardClusters,
            numClusters: numClusters, speakerCount: speakerCount,
            duration: duration, framesPerChunk: framesPerChunk, frameShift: frameShift
        )
        log("Step 5: \(segments.count) final segments")
        return segments
    }

    // MARK: - Segmentation

    func segmentChunks(audio: [Float]) -> [ChunkData] {
        let windowSamples = Int(windowDuration * Double(sampleRate))
        let stepSamples = Int(windowDuration * stepRatio * Double(sampleRate))

        // 1. Collect all chunk offsets
        var offsets = [Int]()
        var offset = 0
        while offset < audio.count {
            offsets.append(offset)
            offset += stepSamples
        }
        let numChunks = offsets.count
        guard numChunks > 0 else { return [] }

        // 2. Build batched waveform tensor (single flat array, memcpy per chunk)
        var batchAudio = [Float](repeating: 0, count: numChunks * windowSamples)
        for (ci, off) in offsets.enumerated() {
            let end = min(off + windowSamples, audio.count)
            let copyCount = end - off
            batchAudio.withUnsafeMutableBufferPointer { dst in
                audio.withUnsafeBufferPointer { src in
                    dst.baseAddress!.advanced(by: ci * windowSamples)
                        .update(from: src.baseAddress!.advanced(by: off), count: copyCount)
                }
            }
        }

        // 3. Single batched model call
        let waveform = MLXArray(batchAudio).reshaped([numChunks, 1, windowSamples])
        let logits = segModel(waveform)  // (numChunks, T, 7)

        // 4. Decode and binarize all chunks (no eval between model and decode)
        var allProbs = [MLXArray]()
        var allBin = [MLXArray]()
        for ci in 0..<numChunks {
            let chunkLogits = logits[ci]  // (T, 7) - slicing is lazy
            let probs = PowersetMapping.decode(chunkLogits)
            let bin = PowersetMapping.binarize(probs)
            allProbs.append(probs)
            allBin.append(bin)
        }

        // 5. Single eval for everything
        eval(allProbs + allBin)

        // 6. Reclaim seg model buffers. Cap cache so embedding batches don't re-bloat.
        Memory.cacheLimit = 1 * 1024 * 1024 * 1024  // 1 GB
        Memory.clearCache()

        // 7. Convert to Swift arrays
        var chunks = [ChunkData]()
        for ci in 0..<numChunks {
            let numFrames = allProbs[ci].shape[0]
            let spFlat: [Float] = allProbs[ci].reshaped([-1]).asArray(Float.self)
            let binFlat: [Float] = allBin[ci].reshaped([-1]).asArray(Float.self)

            var probsArr = [[Float]](repeating: [Float](repeating: 0, count: numLocalSpeakers), count: numFrames)
            var binArr = [[Float]](repeating: [Float](repeating: 0, count: numLocalSpeakers), count: numFrames)
            for f in 0..<numFrames {
                for s in 0..<numLocalSpeakers {
                    probsArr[f][s] = spFlat[f * numLocalSpeakers + s]
                    binArr[f][s] = binFlat[f * numLocalSpeakers + s]
                }
            }

            chunks.append(ChunkData(offsetSamples: offsets[ci], probs: probsArr, binarized: binArr))
        }

        return chunks
    }

    // MARK: - Speaker Count

    func estimateSpeakerCount(
        chunks: [ChunkData], duration: Double, frameShift: Double
    ) -> [Int] {
        let totalFrames = Int(duration / frameShift) + 1
        var countSum = [Double](repeating: 0, count: totalFrames)
        var countN = [Double](repeating: 0, count: totalFrames)

        for chunk in chunks {
            let frameOffset = Int((Double(chunk.offsetSamples) / Double(sampleRate) / frameShift).rounded())
            for (i, row) in chunk.binarized.enumerated() {
                let globalIdx = frameOffset + i
                guard globalIdx < totalFrames else { break }
                let localCount = Double(row.reduce(0, +))
                countSum[globalIdx] += localCount
                countN[globalIdx] += 1
            }
        }

        return (0..<totalFrames).map { t in
            countN[t] > 0 ? Int((countSum[t] / countN[t]).rounded()) : 0
        }
    }

    // MARK: - Embedding Extraction

    func extractChunkEmbeddings(
        audio: [Float], chunks: [ChunkData]
    ) -> ([[([Float])?]], [[Bool]]) {
        let windowSamples = Int(windowDuration * Double(sampleRate))
        let nChunks = chunks.count
        var valid = [[Bool]](repeating: [Bool](repeating: false, count: numLocalSpeakers), count: nChunks)
        var embeddings = [[([Float])?]](
            repeating: [([Float])?](repeating: nil, count: numLocalSpeakers), count: nChunks
        )

        // 1. Collect metadata with CPU-side audio (no MLXArrays yet)
        struct EmbMeta {
            let chunkIdx: Int
            let speakerIdx: Int
            let activeAudio: [Float]  // CPU-only, no GPU allocation
            let numFrames: Int
        }

        var metas = [EmbMeta]()
        for (c, chunk) in chunks.enumerated() {
            let end = min(chunk.offsetSamples + windowSamples, audio.count)
            let chunkAudio = Array(audio[chunk.offsetSamples..<end])
            let frameShift = windowDuration / Double(chunk.binarized.count)

            for s in 0..<numLocalSpeakers {
                let activity = chunk.binarized.map { $0[s] }
                let meanActivity = activity.reduce(0, +) / Float(activity.count)
                guard meanActivity >= minActiveRatio else { continue }

                var activeAudio = maskAudio(
                    audio: chunkAudio, frameMask: activity, frameShift: frameShift
                )
                let minSamples = Int(Double(sampleRate) * 0.5)
                if activeAudio.count < minSamples {
                    activeAudio += [Float](repeating: 0, count: minSamples - activeAudio.count)
                }

                // Pre-compute frame count from audio length (matches FBank.compute formula)
                let numFrames = max(0, (activeAudio.count - 400) / 160 + 1)
                metas.append(EmbMeta(
                    chunkIdx: c, speakerIdx: s,
                    activeAudio: activeAudio, numFrames: numFrames
                ))
            }
        }

        guard !metas.isEmpty else { return (embeddings, valid) }

        // 2. Sort by frame count for efficient batching (minimizes padding waste)
        let sortedIdx = metas.indices.sorted { metas[$0].numFrames < metas[$1].numFrames }

        // 3. Batched inference with masked TSTP pooling.
        //    Fbanks computed on-demand per batch to bound GPU memory.
        let batchSize = 64

        for start in stride(from: 0, to: sortedIdx.count, by: batchSize) {
            let bEnd = min(start + batchSize, sortedIdx.count)
            let batchIndices = Array(sortedIdx[start..<bEnd])
            let maxT = metas[batchIndices.last!].numFrames

            var paddedFBs = [MLXArray]()
            var lengths = [Int32]()
            for idx in batchIndices {
                let fbank = FBank.computeCentered(MLXArray(metas[idx].activeAudio))
                let fb = fbank[0]  // (T, 80) — remove batch dim
                let pad = maxT - metas[idx].numFrames
                if pad > 0 {
                    paddedFBs.append(MLX.padded(fb, widths: [[0, pad], 0] as [IntOrPair]))
                } else {
                    paddedFBs.append(fb)
                }
                lengths.append(Int32(postConvTime(metas[idx].numFrames)))
            }

            let batchFB = concatenated(
                paddedFBs.map { expandedDimensions($0, axis: 0) }, axis: 0
            )  // (B, maxT, 80)
            let emb = embModel(batchFB, lengths: MLXArray(lengths))  // (B, 256)
            eval(emb)

            // Convert to Swift arrays immediately to free GPU memory
            for (i, origIdx) in batchIndices.enumerated() {
                let meta = metas[origIdx]
                embeddings[meta.chunkIdx][meta.speakerIdx] = emb[i].asArray(Float.self)
                valid[meta.chunkIdx][meta.speakerIdx] = true
            }
        }

        return (embeddings, valid)
    }

    // MARK: - Clustering

    func clusterEmbeddings(
        embeddings: [[([Float])?]], valid: [[Bool]]
    ) -> ([[Int]], Int) {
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
            }
            return (hardClusters, validEmbs.count)
        }

        let labels = Clustering.cluster(
            embeddings: validEmbs, threshold: clusteringThreshold
        )

        for (idx, (c, s)) in validIndices.enumerated() {
            hardClusters[c][s] = labels[idx]
        }

        let numClusters = (labels.max() ?? -1) + 1

        // Fallback: assign remaining valid-but-unassigned embeddings to nearest centroid
        // (matches Python pipeline lines 243-257)
        if numClusters > 0 {
            let dim = validEmbs[0].count
            var centroids = [[Float]](repeating: [Float](repeating: 0, count: dim), count: numClusters)
            var counts = [Int](repeating: 0, count: numClusters)
            for (emb, label) in zip(validEmbs, labels) {
                for d in 0..<dim { centroids[label][d] += emb[d] }
                counts[label] += 1
            }
            for k in 0..<numClusters {
                let c = max(Float(counts[k]), 1.0)
                for d in 0..<dim { centroids[k][d] /= c }
            }

            for c in 0..<nChunks {
                for s in 0..<numLocalSpeakers {
                    if hardClusters[c][s] == -1, let emb = embeddings[c][s] {
                        // Normalize embedding
                        let norm = sqrt(emb.reduce(0) { $0 + $1 * $1 })
                        let scale = max(norm, Float(1e-8))
                        let normedEmb = emb.map { $0 / scale }
                        // Find nearest centroid
                        var bestK = 0
                        var bestDist: Float = .greatestFiniteMagnitude
                        for k in 0..<numClusters {
                            var sim: Float = 0
                            for d in 0..<dim { sim += centroids[k][d] * normedEmb[d] }
                            let dist = 1.0 - sim
                            if dist < bestDist { bestDist = dist; bestK = k }
                        }
                        hardClusters[c][s] = bestK
                    }
                }
            }
        }

        return (hardClusters, numClusters)
    }

    // MARK: - Reconstruction

    func reconstruct(
        chunks: [ChunkData], hardClusters: [[Int]],
        numClusters: Int, speakerCount: [Int],
        duration: Double, framesPerChunk: Int, frameShift: Double
    ) -> [DiarizationSegment] {
        let totalFrames = speakerCount.count

        var globalSum = [[Double]](
            repeating: [Double](repeating: 0, count: numClusters), count: totalFrames
        )
        var globalCount = [Double](repeating: 0, count: totalFrames)

        for (ci, chunk) in chunks.enumerated() {
            let frameOffset = Int((Double(chunk.offsetSamples) / Double(sampleRate) / frameShift).rounded())
            var chunkGlobal = [[Double]](
                repeating: [Double](repeating: 0, count: numClusters), count: framesPerChunk
            )
            for s in 0..<numLocalSpeakers {
                let k = hardClusters[ci][s]
                guard k >= 0 else { continue }
                for f in 0..<framesPerChunk {
                    chunkGlobal[f][k] = max(chunkGlobal[f][k], Double(chunk.probs[f][s]))
                }
            }

            for f in 0..<framesPerChunk {
                let globalIdx = frameOffset + f
                guard globalIdx < totalFrames else { break }
                for k in 0..<numClusters {
                    globalSum[globalIdx][k] += chunkGlobal[f][k]
                }
                globalCount[globalIdx] += 1
            }
        }

        // Average overlapping windows
        for t in 0..<totalFrames where globalCount[t] > 0 {
            for k in 0..<numClusters {
                globalSum[t][k] /= globalCount[t]
            }
        }

        // Apply speaker count: keep top-k speakers per frame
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

        return activationsToSegments(
            activations: activations, frameShift: frameShift, duration: duration
        )
    }

    // MARK: - Helpers

    func maskAudio(audio: [Float], frameMask: [Float], frameShift: Double) -> [Float] {
        let samplesPerFrame = Int(frameShift * Double(sampleRate))
        var pieces = [Float]()
        for (f, active) in frameMask.enumerated() {
            guard active > 0.5 else { continue }
            let start = f * samplesPerFrame
            let end = min(start + samplesPerFrame, audio.count)
            guard start < audio.count else { continue }
            pieces.append(contentsOf: audio[start..<end])
        }
        return pieces
    }

    func activationsToSegments(
        activations: [[Double]], frameShift: Double, duration: Double
    ) -> [DiarizationSegment] {
        let numClusters = activations.first?.count ?? 0
        var segments = [DiarizationSegment]()

        for k in 0..<numClusters {
            var inSeg = false
            var segStart = 0.0
            for t in 0..<activations.count {
                let time = Double(t) * frameShift
                if activations[t][k] > 0.5 && !inSeg {
                    segStart = time
                    inSeg = true
                } else if activations[t][k] <= 0.5 && inSeg {
                    if time - segStart > minSegmentDuration {
                        segments.append(DiarizationSegment(
                            start: segStart,
                            end: min(time, duration),
                            speaker: String(format: "SPEAKER_%02d", k)
                        ))
                    }
                    inSeg = false
                }
            }
            if inSeg {
                let segEnd = min(Double(activations.count) * frameShift, duration)
                if segEnd - segStart > minSegmentDuration {
                    segments.append(DiarizationSegment(
                        start: segStart, end: segEnd,
                        speaker: String(format: "SPEAKER_%02d", k)
                    ))
                }
            }
        }

        return segments.sorted { $0.start < $1.start }
    }
}
