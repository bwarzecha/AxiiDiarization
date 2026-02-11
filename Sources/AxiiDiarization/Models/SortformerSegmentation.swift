// CoreML wrapper for Sortformer diarization model.
// Takes mel spectrogram features and returns per-frame speaker probabilities.
//
// Model: nvidia/diar_streaming_sortformer_4spk-v2.1 converted to CoreML (FP32).
// Input:  mel_features (B, 128, T) — NeMo-compatible mel spectrogram
// Output: speaker_probs (B, T/8, 4) — sigmoid probabilities per speaker per frame

import CoreML
import Foundation

public class SortformerSegmentation: @unchecked Sendable {
    public static let numSpeakers = 4
    public static let subsamplingFactor = 8
    /// Output frame duration in seconds: hop_length * subsampling / sample_rate
    public static let frameDuration: Double = 0.08  // 80ms

    /// Detected from CoreML model input shape.
    let fixedMelFrames: Int
    let batchSize: Int

    private let model: MLModel

    /// Pre-allocated CoreML input arrays (reused across predict calls).
    private let melArray: MLMultiArray
    private let lenArray: MLMultiArray

    public init(modelPath: String) throws {
        let modelURL = URL(fileURLWithPath: modelPath)

        // Cache compiled model next to .mlpackage to avoid recompilation
        let cacheURL = modelURL.deletingPathExtension().appendingPathExtension("mlmodelc")
        let compiledURL: URL
        if FileManager.default.fileExists(atPath: cacheURL.path) {
            compiledURL = cacheURL
        } else {
            let tempCompiled = try MLModel.compileModel(at: modelURL)
            try? FileManager.default.copyItem(at: tempCompiled, to: cacheURL)
            compiledURL = cacheURL
        }

        let config = MLModelConfiguration()
        config.computeUnits = .all
        self.model = try MLModel(contentsOf: compiledURL, configuration: config)

        // Detect batch size and mel frames from model input shape
        let desc = self.model.modelDescription
        guard let melInput = desc.inputDescriptionsByName["mel_features"],
              let constraint = melInput.multiArrayConstraint else {
            throw SortformerError.invalidModel
        }
        let shape = constraint.shape
        self.batchSize = shape[0].intValue
        self.fixedMelFrames = shape[2].intValue

        // Pre-allocate input arrays (reused across all predict calls)
        self.melArray = try MLMultiArray(shape: shape, dataType: .float32)
        self.lenArray = try MLMultiArray(
            shape: [NSNumber(value: batchSize)], dataType: .int32
        )
    }

    /// Single-chunk prediction (pads unused batch slots with zeros).
    public func predict(
        melFeatures: [Float], melFrameCount: Int
    ) throws -> (probs: [Float], validFrames: Int) {
        let results = try predictBatch(
            melFeaturesBatch: [(melFeatures, melFrameCount)]
        )
        return results[0]
    }

    /// Batch prediction — up to batchSize chunks in one CoreML call.
    func predictBatch(
        melFeaturesBatch: [(data: [Float], frameCount: Int)]
    ) throws -> [(probs: [Float], validFrames: Int)] {
        let count = melFeaturesBatch.count
        let paddedT = fixedMelFrames
        let numBins = NeMoFBank.numMelBins
        let melDst = melArray.dataPointer.assumingMemoryBound(to: Float.self)
        let sliceSize = numBins * paddedT

        // Fill batch slots
        for b in 0..<batchSize {
            let batchOffset = b * sliceSize
            if b < count {
                let (data, frameCount) = melFeaturesBatch[b]
                let copyFrames = min(frameCount, paddedT)
                data.withUnsafeBufferPointer { src in
                    for bin in 0..<numBins {
                        let srcOff = bin * frameCount
                        let dstOff = batchOffset + bin * paddedT
                        melDst.advanced(by: dstOff)
                            .update(from: src.baseAddress!.advanced(by: srcOff), count: copyFrames)
                        if copyFrames < paddedT {
                            melDst.advanced(by: dstOff + copyFrames)
                                .update(repeating: 0, count: paddedT - copyFrames)
                        }
                    }
                }
                lenArray[b] = NSNumber(value: Int32(min(frameCount, paddedT)))
            } else {
                // Zero unused batch slots
                memset(melDst.advanced(by: batchOffset), 0, sliceSize * MemoryLayout<Float>.size)
                lenArray[b] = NSNumber(value: Int32(0))
            }
        }

        let input = try MLDictionaryFeatureProvider(dictionary: [
            "mel_features": MLFeatureValue(multiArray: melArray),
            "mel_length": MLFeatureValue(multiArray: lenArray),
        ])

        let output = try model.prediction(from: input)
        guard let probs = output.featureValue(for: "speaker_probs")?.multiArrayValue else {
            throw SortformerError.missingOutput
        }

        // Extract per-batch results: output shape is (B, T_out, numSpeakers)
        let tOut = paddedT / Self.subsamplingFactor
        let elementsPerBatch = tOut * Self.numSpeakers

        var results = [(probs: [Float], validFrames: Int)]()
        if probs.dataType == .float16 {
            let ptr = probs.dataPointer.assumingMemoryBound(to: Float16.self)
            for b in 0..<count {
                let start = b * elementsPerBatch
                let batchProbs = (start..<(start + elementsPerBatch)).map { Float(ptr[$0]) }
                let validFrames = (min(melFeaturesBatch[b].frameCount, paddedT)
                    + Self.subsamplingFactor - 1) / Self.subsamplingFactor
                results.append((batchProbs, validFrames))
            }
        } else {
            let ptr = probs.dataPointer.assumingMemoryBound(to: Float.self)
            for b in 0..<count {
                let start = b * elementsPerBatch
                let batchProbs = Array(UnsafeBufferPointer(
                    start: ptr.advanced(by: start), count: elementsPerBatch
                ))
                let validFrames = (min(melFeaturesBatch[b].frameCount, paddedT)
                    + Self.subsamplingFactor - 1) / Self.subsamplingFactor
                results.append((batchProbs, validFrames))
            }
        }

        return results
    }

    /// Convenience: run on raw audio, handling mel extraction.
    public func process(audio: [Float]) throws -> [[Float]] {
        let maxVal = audio.map { abs($0) }.max() ?? 0
        let normalized = audio.map { $0 / (maxVal + 1e-05) }

        let melData = NeMoFBank.compute(normalized)
        let melFrameCount = melData.count / NeMoFBank.numMelBins

        let (flatProbs, validFrames) = try predict(
            melFeatures: melData, melFrameCount: melFrameCount
        )

        let numFrames = min(validFrames, flatProbs.count / Self.numSpeakers)
        var result = [[Float]]()
        result.reserveCapacity(numFrames)
        for t in 0..<numFrames {
            let offset = t * Self.numSpeakers
            result.append(Array(flatProbs[offset..<(offset + Self.numSpeakers)]))
        }
        return result
    }
}

enum SortformerError: Error, LocalizedError {
    case missingOutput
    case invalidModel

    var errorDescription: String? {
        switch self {
        case .missingOutput:
            return "CoreML model did not return 'speaker_probs' output"
        case .invalidModel:
            return "CoreML model missing expected 'mel_features' input"
        }
    }
}
