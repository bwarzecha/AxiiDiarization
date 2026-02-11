// Pipeline steps extracted for incremental (streaming) use.
// Segmentation, speaker count, embedding extraction, and helper functions.

import Dispatch
import Foundation

extension DiarizationPipeline {
    // MARK: - Segmentation (Sortformer)

    func segmentChunksSortformer(audio: [Float], startOffset: Int = 0) -> [ChunkData] {
        let windowSamples = Int(windowDuration * Double(sampleRate))
        let stepSamples = Int(windowDuration * stepRatio * Double(sampleRate))

        var offsets = [Int]()
        var offset = startOffset
        while offset < audio.count {
            offsets.append(offset)
            offset += stepSamples
        }
        guard !offsets.isEmpty else { return [] }

        @Sendable func prepareMel(at off: Int) -> (data: [Float], frameCount: Int) {
            let end = min(off + windowSamples, audio.count)
            let chunkAudio = Array(audio[off..<end])
            let maxVal = chunkAudio.map { abs($0) }.max() ?? 0
            let normalized = chunkAudio.map { $0 / (maxVal + 1e-05) }
            let melData = NeMoFBank.compute(normalized)
            return (melData, melData.count / NeMoFBank.numMelBins)
        }

        let modelBatch = sortformerModel.batchSize
        var chunks = [ChunkData]()
        var melTime = 0.0
        var coremlTime = 0.0

        // Pipeline: prepare mel for next batch while CoreML processes current batch
        let melQueue = DispatchQueue(label: "sortformer.mel")
        var nextBatchMel: [(data: [Float], frameCount: Int)]?

        // Pre-compute mel for first batch
        let firstEnd = min(modelBatch, offsets.count)
        let mt0 = CFAbsoluteTimeGetCurrent()
        var currentBatchMel = (0..<firstEnd).map { prepareMel(at: offsets[$0]) }
        melTime += CFAbsoluteTimeGetCurrent() - mt0

        for batchStart in stride(from: 0, to: offsets.count, by: modelBatch) {
            let batchEnd = min(batchStart + modelBatch, offsets.count)
            let batchOffsets = Array(offsets[batchStart..<batchEnd])

            // Start mel for next batch in background (overlaps with CoreML)
            let nextStart = batchStart + modelBatch
            if nextStart < offsets.count {
                let nextEnd = min(nextStart + modelBatch, offsets.count)
                let nextOffsets = Array(offsets[nextStart..<nextEnd])
                melQueue.async {
                    let t = CFAbsoluteTimeGetCurrent()
                    nextBatchMel = nextOffsets.map { prepareMel(at: $0) }
                    melTime += CFAbsoluteTimeGetCurrent() - t
                }
            }

            // Batch CoreML prediction
            do {
                let ct0 = CFAbsoluteTimeGetCurrent()
                let batchResults = try sortformerModel.predictBatch(
                    melFeaturesBatch: currentBatchMel
                )
                coremlTime += CFAbsoluteTimeGetCurrent() - ct0

                for (i, result) in batchResults.enumerated() {
                    let numFrames = min(
                        result.validFrames,
                        result.probs.count / SortformerSegmentation.numSpeakers
                    )
                    guard numFrames > 0 else { continue }

                    let sigmoids = (0..<numFrames).map { t in
                        let off = t * SortformerSegmentation.numSpeakers
                        return Array(result.probs[off..<(off + SortformerSegmentation.numSpeakers)])
                    }
                    let binarized = sigmoids.map { frame in
                        frame.map { $0 > sigmoidThreshold ? Float(1.0) : Float(0.0) }
                    }
                    chunks.append(ChunkData(
                        offsetSamples: batchOffsets[i], probs: sigmoids, binarized: binarized
                    ))
                }
            } catch {
                log("  Sortformer batch error: \(error)")
            }

            // Wait for next batch mel
            if nextStart < offsets.count {
                melQueue.sync { currentBatchMel = nextBatchMel! }
            }
        }

        let numBatches = (offsets.count + modelBatch - 1) / modelBatch
        log("Sortformer timing: mel=\(String(format: "%.2f", melTime))s coreml=\(String(format: "%.2f", coremlTime))s (\(offsets.count) chunks, \(numBatches) batches)")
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

                var activeAudio = Self.maskAudio(
                    audio: chunkAudio, frameMask: activity, frameShift: frameShift
                )
                let minSamples = Int(Double(sampleRate) * minEmbPadding)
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

        // CoreML path: split long audio into 300-frame sub-chunks,
        // compute embedding per sub-chunk, average for stability.
        let modelFrames = 300   // CoreML model's fixed input size (~3s)
        let minChunkFrames = 50 // minimum usable sub-chunk (~0.5s)

        // Process metas concurrently — FBank runs on CPU while CoreML dispatches to ANE.
        // Per-index storage avoids data races (each iteration writes to its own slot).
        var results = [(embedding: [Float], chunkIdx: Int, speakerIdx: Int)?](
            repeating: nil, count: metas.count
        )

        DispatchQueue.concurrentPerform(iterations: metas.count) { i in
            let meta = metas[i]
            let fbankFlat = FBank.computeCentered(meta.activeAudio)
            let totalFrames = meta.numFrames

            guard totalFrames >= minChunkFrames else { return }

            var subEmbeddings = [[Float]]()
            var frameOffset = 0
            while frameOffset < totalFrames {
                let remaining = totalFrames - frameOffset
                let chunkLen = (remaining <= modelFrames + minChunkFrames) ? remaining : modelFrames
                guard chunkLen >= minChunkFrames else { break }

                let startIdx = frameOffset * 80
                let endIdx = min((frameOffset + chunkLen) * 80, fbankFlat.count)
                let subFbank = Array(fbankFlat[startIdx..<endIdx])

                do {
                    let emb = try embModel.predict(
                        melFeatures: subFbank, melFrameCount: chunkLen
                    )
                    subEmbeddings.append(emb)
                } catch {
                    // CoreML error for this sub-chunk — skip it
                }

                frameOffset += modelFrames
            }

            guard !subEmbeddings.isEmpty else { return }

            let dim = subEmbeddings[0].count
            var avgEmb = [Float](repeating: 0, count: dim)
            for emb in subEmbeddings {
                for d in 0..<dim { avgEmb[d] += emb[d] }
            }
            let scale = 1.0 / Float(subEmbeddings.count)
            results[i] = (avgEmb.map { $0 * scale }, meta.chunkIdx, meta.speakerIdx)
        }

        // Merge concurrent results
        for result in results {
            guard let r = result else { continue }
            embeddings[r.chunkIdx][r.speakerIdx] = r.embedding
            valid[r.chunkIdx][r.speakerIdx] = true
        }

        return (embeddings, valid)
    }

    // MARK: - Static Helpers

    static func maskAudio(audio: [Float], frameMask: [Float], frameShift: Double) -> [Float] {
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

    static func activationsToSegments(
        activations: [[Double]], speakers: [Speaker],
        frameShift: Double, duration: Double
    ) -> [DiarizationSegment] {
        let numClusters = speakers.count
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
                            speaker: speakers[k]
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
                        speaker: speakers[k]
                    ))
                }
            }
        }

        return segments.sorted { $0.start < $1.start }
    }
}
