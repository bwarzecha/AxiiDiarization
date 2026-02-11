// Pipeline steps extracted for incremental (streaming) use.
// Segmentation, speaker count, embedding extraction, and helper functions.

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
                let melData = NeMoFBank.compute(normalized)
                let melFrameCount = melData.count / NeMoFBank.numMelBins
                let t1 = CFAbsoluteTimeGetCurrent()
                melTime += t1 - t0

                let (flatProbs, validFrames) = try sortformerModel.predict(
                    melFeatures: melData, melFrameCount: melFrameCount
                )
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

                var activeAudio = Self.maskAudio(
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

        // CoreML path: split long audio into 300-frame sub-chunks,
        // compute embedding per sub-chunk, average for stability.
        let modelFrames = 300   // CoreML model's fixed input size (~3s)
        let minChunkFrames = 50 // minimum usable sub-chunk (~0.5s)

        for meta in metas {
            let fbankFlat = FBank.computeCentered(meta.activeAudio)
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
                    let emb = try embModel.predict(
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
