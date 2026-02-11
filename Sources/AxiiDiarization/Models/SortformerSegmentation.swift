// CoreML wrapper for Sortformer diarization model.
// Takes mel spectrogram features and returns per-frame speaker probabilities.
//
// Model: nvidia/diar_streaming_sortformer_4spk-v2.1 converted to CoreML (FP32).
// Input:  mel_features (1, 128, T) — NeMo-compatible mel spectrogram
// Output: speaker_probs (1, T/8, 4) — sigmoid probabilities per speaker per frame

import CoreML
@preconcurrency import MLX
import Foundation

public class SortformerSegmentation: @unchecked Sendable {
    public static let numSpeakers = 4
    public static let subsamplingFactor = 8
    /// Output frame duration in seconds: hop_length * subsampling / sample_rate
    public static let frameDuration: Double = 0.08  // 80ms

    /// Fixed mel frame count the CoreML model was compiled with.
    /// All inputs are zero-padded to this length; model masks via mel_length.
    private static let fixedMelFrames = 3000

    private let model: MLModel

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
    }

    /// Run Sortformer inference on mel features.
    /// - Parameters:
    ///   - melFeatures: flat (128 * T) mel spectrogram from NeMoFBank.compute()
    ///   - melFrameCount: T, the number of mel frames
    /// - Returns: flat (T_out * 4) speaker probabilities where T_out = paddedT / 8
    public func predict(melFeatures: [Float], melFrameCount: Int) throws -> (probs: [Float], validFrames: Int) {
        // Pad to fixed shape for GPU/ANE dispatch
        let paddedT = Self.fixedMelFrames
        let totalInput = NeMoFBank.numMelBins * paddedT

        // Prepare input: (1, 128, paddedT) as Float32
        let melArray = try MLMultiArray(
            shape: [1, NSNumber(value: NeMoFBank.numMelBins), NSNumber(value: paddedT)],
            dataType: .float32
        )
        let melDst = melArray.dataPointer.assumingMemoryBound(to: Float.self)
        // Copy row-by-row: source layout is (128, melFrameCount), dest is (128, paddedT).
        // Flat copy would misalign rows when melFrameCount != paddedT.
        let copyFrames = min(melFrameCount, paddedT)
        melFeatures.withUnsafeBufferPointer { src in
            for bin in 0..<NeMoFBank.numMelBins {
                let srcOff = bin * melFrameCount
                let dstOff = bin * paddedT
                melDst.advanced(by: dstOff)
                    .update(from: src.baseAddress!.advanced(by: srcOff), count: copyFrames)
                if copyFrames < paddedT {
                    melDst.advanced(by: dstOff + copyFrames)
                        .update(repeating: 0, count: paddedT - copyFrames)
                }
            }
        }

        // Length input: actual mel frame count (clamped to padded size for masking)
        let clampedLen = min(melFrameCount, paddedT)
        let lenArray = try MLMultiArray(shape: [1], dataType: .int32)
        lenArray[0] = NSNumber(value: Int32(clampedLen))

        let input = try MLDictionaryFeatureProvider(dictionary: [
            "mel_features": MLFeatureValue(multiArray: melArray),
            "mel_length": MLFeatureValue(multiArray: lenArray),
        ])

        let output = try model.prediction(from: input)
        guard let probs = output.featureValue(for: "speaker_probs")?.multiArrayValue else {
            throw SortformerError.missingOutput
        }

        // Extract output — model outputs Float16, convert to Float32
        let totalElements = probs.count
        let result: [Float]
        if probs.dataType == .float16 {
            let ptr = probs.dataPointer.assumingMemoryBound(to: Float16.self)
            result = (0..<totalElements).map { Float(ptr[$0]) }
        } else {
            let ptr = probs.dataPointer.assumingMemoryBound(to: Float.self)
            result = Array(UnsafeBufferPointer(start: ptr, count: totalElements))
        }

        // Valid output frames = ceil(melFrameCount / subsamplingFactor)
        // The model masks padded frames to zero via mel_length
        let validFrames = (melFrameCount + Self.subsamplingFactor - 1) / Self.subsamplingFactor
        return (result, validFrames)
    }

    /// Convenience: run on raw audio, handling mel extraction.
    /// - Parameter audio: raw float32 audio at 16kHz
    /// - Returns: (T_out, numSpeakers) speaker probabilities
    public func process(audio: [Float]) throws -> [[Float]] {
        // NeMo normalization: (1 / (max + eps)) * signal
        let maxVal = audio.map { abs($0) }.max() ?? 0
        let normalized = audio.map { $0 / (maxVal + 1e-05) }

        // Compute mel features
        let waveform = MLXArray(normalized)
        let mel = NeMoFBank.compute(waveform)
        MLX.eval(mel)

        let melFrameCount = mel.shape[1]
        let melData: [Float] = mel.asArray(Float.self)

        // Run CoreML prediction
        let (flatProbs, validFrames) = try predict(melFeatures: melData, melFrameCount: melFrameCount)

        // Reshape to (validFrames, numSpeakers), trimming padded output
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

    var errorDescription: String? {
        switch self {
        case .missingOutput:
            return "CoreML model did not return 'speaker_probs' output"
        }
    }
}
