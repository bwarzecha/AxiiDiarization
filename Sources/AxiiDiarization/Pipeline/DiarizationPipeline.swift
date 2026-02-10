// Full speaker diarization pipeline.
// Sliding window segmentation -> embedding extraction -> clustering -> reconstruction.
// Supports both PyanNet (MLX) and Sortformer (CoreML) segmentation backends.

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
    let probs: [[Float]]       // (numFrames, numLocalSpeakers) speaker probabilities
    let binarized: [[Float]]   // (numFrames, numLocalSpeakers) binary activations
}

// MARK: - Constants

private let sampleRate = 16000
private let clusteringThreshold: Float = 0.5
private let minActiveRatio: Float = 0.2
private let minSegmentDuration: Double = 0.1
private let sigmoidThreshold: Float = 0.5

/// Post-ResNet time dimension: 3 stride-2 Conv2d layers each halve time.
private func postConvTime(_ t: Int) -> Int {
    var t = t
    for _ in 0..<3 { t = (t - 1) / 2 + 1 }
    return t
}

// MARK: - Pipeline

public class DiarizationPipeline {
    // Segmentation backend (one or the other)
    private let pyannetModel: PyanNet?
    private let sortformerModel: SortformerSegmentation?

    private let embModelMLX: ResNet34Embedding?
    private let embModelCoreML: ResNet34CoreML?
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

    public func run(audio: [Float]) -> [DiarizationSegment] {
        let duration = Double(audio.count) / Double(sampleRate)

        // Step 1: Per-chunk segmentation
        let chunks: [ChunkData]
        if sortformerModel != nil {
            chunks = segmentChunksSortformer(audio: audio)
        } else {
            chunks = segmentChunksPyanNet(audio: audio)
        }
        guard let first = chunks.first else { return [] }

        let framesPerChunk = first.probs.count
        let frameShift = windowDuration / Double(framesPerChunk)
        log("Step 1: \(chunks.count) chunks, \(framesPerChunk) frames/chunk, frameShift=\(String(format: "%.4f", frameShift))s")

        if verbose {
            for (i, chunk) in chunks.enumerated() {
                let meanAct = (0..<numLocalSpeakers).map { s in
                    chunk.binarized.map { $0[s] }.reduce(0, +) / Float(chunk.binarized.count)
                }
                let maxAct = meanAct.max() ?? 0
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

    // MARK: - Segmentation (PyanNet)

    func segmentChunksPyanNet(audio: [Float]) -> [ChunkData] {
        guard let segModel = pyannetModel else { return [] }

        let windowSamples = Int(windowDuration * Double(sampleRate))
        let stepSamples = Int(windowDuration * stepRatio * Double(sampleRate))

        var offsets = [Int]()
        var offset = 0
        while offset < audio.count {
            offsets.append(offset)
            offset += stepSamples
        }
        let numChunks = offsets.count
        guard numChunks > 0 else { return [] }

        // Build batched waveform tensor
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

        let waveform = MLXArray(batchAudio).reshaped([numChunks, 1, windowSamples])
        let logits = segModel(waveform)

        var allProbs = [MLXArray]()
        var allBin = [MLXArray]()
        for ci in 0..<numChunks {
            let chunkLogits = logits[ci]
            let probs = PowersetMapping.decode(chunkLogits)
            let bin = PowersetMapping.binarize(probs)
            allProbs.append(probs)
            allBin.append(bin)
        }
        eval(allProbs + allBin)

        Memory.cacheLimit = 1 * 1024 * 1024 * 1024
        Memory.clearCache()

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

    // MARK: - Segmentation (Sortformer)

    func segmentChunksSortformer(audio: [Float]) -> [ChunkData] {
        guard let sfModel = sortformerModel else { return [] }

        let windowSamples = Int(windowDuration * Double(sampleRate))
        let stepSamples = Int(windowDuration * stepRatio * Double(sampleRate))

        var offsets = [Int]()
        var offset = 0
        while offset < audio.count {
            offsets.append(offset)
            offset += stepSamples
        }
        guard !offsets.isEmpty else { return [] }

        var chunks = [ChunkData]()
        var melTime = 0.0
        var coremlTime = 0.0
        for off in offsets {
            let end = min(off + windowSamples, audio.count)
            let chunkAudio = Array(audio[off..<end])

            // Sortformer process: normalize + mel + CoreML
            let sigmoids: [[Float]]
            do {
                let t0 = CFAbsoluteTimeGetCurrent()
                let maxVal = chunkAudio.map { abs($0) }.max() ?? 0
                let normalized = chunkAudio.map { $0 / (maxVal + 1e-05) }
                let waveform = MLXArray(normalized)
                let mel = NeMoFBank.compute(waveform)
                MLX.eval(mel)
                let melFrameCount = mel.shape[1]
                let melData: [Float] = mel.asArray(Float.self)
                let t1 = CFAbsoluteTimeGetCurrent()
                melTime += t1 - t0

                let (flatProbs, validFrames) = try sfModel.predict(melFeatures: melData, melFrameCount: melFrameCount)
                let t2 = CFAbsoluteTimeGetCurrent()
                coremlTime += t2 - t1

                let numFrames = min(validFrames, flatProbs.count / SortformerSegmentation.numSpeakers)
                sigmoids = (0..<numFrames).map { t in
                    let offset = t * SortformerSegmentation.numSpeakers
                    return Array(flatProbs[offset..<(offset + SortformerSegmentation.numSpeakers)])
                }
            } catch {
                log("  Sortformer error for chunk at \(off): \(error)")
                continue
            }

            let numFrames = sigmoids.count
            guard numFrames > 0 else { continue }

            // Binarize sigmoid output at threshold
            let binarized = sigmoids.map { frame in
                frame.map { $0 > sigmoidThreshold ? Float(1.0) : Float(0.0) }
            }

            chunks.append(ChunkData(
                offsetSamples: off, probs: sigmoids, binarized: binarized
            ))
        }
        log("Sortformer timing: mel=\(String(format: "%.2f", melTime))s coreml=\(String(format: "%.2f", coremlTime))s (\(offsets.count) chunks)")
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

        struct EmbMeta {
            let chunkIdx: Int
            let speakerIdx: Int
            let activeAudio: [Float]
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

                let numFrames = max(0, (activeAudio.count - 400) / 160 + 1)
                metas.append(EmbMeta(
                    chunkIdx: c, speakerIdx: s,
                    activeAudio: activeAudio, numFrames: numFrames
                ))
            }
        }

        guard !metas.isEmpty else { return (embeddings, valid) }

        if let coremlEmb = embModelCoreML {
            // CoreML path: split long audio into 300-frame sub-chunks,
            // compute embedding per sub-chunk, average for stability.
            let modelFrames = 300   // CoreML model's fixed input size (~3s)
            let minChunkFrames = 50 // minimum usable sub-chunk (~0.5s)

            for meta in metas {
                let fbank = FBank.computeCentered(MLXArray(meta.activeAudio))
                eval(fbank)
                let fbankFlat: [Float] = fbank[0].asArray(Float.self)
                let totalFrames = meta.numFrames

                guard totalFrames >= minChunkFrames else { continue }

                // Split into sub-chunks, compute embedding per sub-chunk
                var subEmbeddings = [[Float]]()
                var frameOffset = 0
                while frameOffset < totalFrames {
                    let remaining = totalFrames - frameOffset
                    // If remainder < full chunk + minimum, take it all as one
                    let chunkLen = (remaining <= modelFrames + minChunkFrames) ? remaining : modelFrames
                    guard chunkLen >= minChunkFrames else { break }

                    let startIdx = frameOffset * 80
                    let endIdx = min((frameOffset + chunkLen) * 80, fbankFlat.count)
                    let subFbank = Array(fbankFlat[startIdx..<endIdx])

                    do {
                        let emb = try coremlEmb.predict(
                            melFeatures: subFbank, melFrameCount: chunkLen
                        )
                        subEmbeddings.append(emb)
                    } catch {
                        log("CoreML embedding error: \(error)")
                    }

                    frameOffset += modelFrames
                }

                guard !subEmbeddings.isEmpty else { continue }

                // Average sub-chunk embeddings
                let dim = subEmbeddings[0].count
                var avgEmb = [Float](repeating: 0, count: dim)
                for emb in subEmbeddings {
                    for d in 0..<dim { avgEmb[d] += emb[d] }
                }
                let scale = 1.0 / Float(subEmbeddings.count)
                embeddings[meta.chunkIdx][meta.speakerIdx] = avgEmb.map { $0 * scale }
                valid[meta.chunkIdx][meta.speakerIdx] = true
                if verbose && subEmbeddings.count > 1 {
                    log("  emb c[\(meta.chunkIdx)]s[\(meta.speakerIdx)]: \(totalFrames) frames -> \(subEmbeddings.count) sub-chunks")
                }
            }
        } else if let mlxEmb = embModelMLX {
            // MLX path: batched inference
            let sortedIdx = metas.indices.sorted { metas[$0].numFrames < metas[$1].numFrames }
            let batchSize = 64

            for start in stride(from: 0, to: sortedIdx.count, by: batchSize) {
                let bEnd = min(start + batchSize, sortedIdx.count)
                let batchIndices = Array(sortedIdx[start..<bEnd])
                let maxT = metas[batchIndices.last!].numFrames

                var paddedFBs = [MLXArray]()
                var lengths = [Int32]()
                for idx in batchIndices {
                    let fbank = FBank.computeCentered(MLXArray(metas[idx].activeAudio))
                    let fb = fbank[0]  // (T, 80)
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
                )
                let emb = mlxEmb(batchFB, lengths: MLXArray(lengths))
                eval(emb)

                for (i, origIdx) in batchIndices.enumerated() {
                    let meta = metas[origIdx]
                    embeddings[meta.chunkIdx][meta.speakerIdx] = emb[i].asArray(Float.self)
                    valid[meta.chunkIdx][meta.speakerIdx] = true
                }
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
                        let norm = sqrt(emb.reduce(0) { $0 + $1 * $1 })
                        let scale = max(norm, Float(1e-8))
                        let normedEmb = emb.map { $0 / scale }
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

enum PipelineError: Error, LocalizedError {
    case noEmbeddingModel

    var errorDescription: String? {
        switch self {
        case .noEmbeddingModel:
            return "Either embWeightsPath or embModelPath must be provided"
        }
    }
}
