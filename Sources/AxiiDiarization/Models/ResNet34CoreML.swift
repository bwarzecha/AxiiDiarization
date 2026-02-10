// CoreML wrapper for WeSpeaker ResNet34 speaker embedding model.
// Takes mel filterbank features and returns 256-dim speaker embeddings.
//
// Model: WeSpeaker ResNet34 converted to CoreML (FP32).
// Input:  fbank_features (1, 80, T) — Kaldi-compatible centered log-mel features
//         mel_length (1,) — number of valid mel frames
// Output: embedding (1, 256) — speaker embedding vector

import CoreML
import Foundation

public class ResNet34CoreML: @unchecked Sendable {
    public static let embeddingDim = 256
    public static let numMelBins = 80

    /// Fixed mel frame count the CoreML model was compiled with.
    private let fixedMelFrames: Int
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

        // Detect fixed mel frames from model input shape
        let desc = self.model.modelDescription
        guard let fbankInput = desc.inputDescriptionsByName["fbank_features"],
              let constraint = fbankInput.multiArrayConstraint else {
            throw ResNet34CoreMLError.invalidModel
        }
        self.fixedMelFrames = constraint.shape[2].intValue
    }

    /// Run embedding inference on mel features.
    /// - Parameters:
    ///   - melFeatures: flat (T * 80) mel features from FBank (time-major: [f0_b0..f0_b79, f1_b0..])
    ///   - melFrameCount: T, the number of mel frames
    /// - Returns: 256-dim speaker embedding
    public func predict(melFeatures: [Float], melFrameCount: Int) throws -> [Float] {
        let paddedT = fixedMelFrames
        let numBins = Self.numMelBins

        // Prepare input: (1, 80, paddedT) as Float32
        // FBank output is time-major (T, 80), CoreML expects feature-major (80, T)
        let melArray = try MLMultiArray(
            shape: [1, NSNumber(value: numBins), NSNumber(value: paddedT)],
            dataType: .float32
        )
        let melDst = melArray.dataPointer.assumingMemoryBound(to: Float.self)
        let copyFrames = min(melFrameCount, paddedT)

        // Transpose + pad: (T, 80) time-major -> (80, paddedT) feature-major
        melFeatures.withUnsafeBufferPointer { src in
            for bin in 0..<numBins {
                let dstOff = bin * paddedT
                for t in 0..<copyFrames {
                    melDst[dstOff + t] = src[t * numBins + bin]
                }
                if copyFrames < paddedT {
                    melDst.advanced(by: dstOff + copyFrames)
                        .update(repeating: 0, count: paddedT - copyFrames)
                }
            }
        }

        // Length input: actual mel frame count (clamped to padded size)
        let clampedLen = min(melFrameCount, paddedT)
        let lenArray = try MLMultiArray(shape: [1], dataType: .int32)
        lenArray[0] = NSNumber(value: Int32(clampedLen))

        let input = try MLDictionaryFeatureProvider(dictionary: [
            "fbank_features": MLFeatureValue(multiArray: melArray),
            "mel_length": MLFeatureValue(multiArray: lenArray),
        ])

        let output = try model.prediction(from: input)
        guard let embOutput = output.featureValue(for: "embedding")?.multiArrayValue else {
            throw ResNet34CoreMLError.missingOutput
        }

        // Extract 256-dim embedding, handling Float16 if needed
        let totalElements = embOutput.count
        if embOutput.dataType == .float16 {
            let ptr = embOutput.dataPointer.assumingMemoryBound(to: Float16.self)
            return (0..<totalElements).map { Float(ptr[$0]) }
        } else {
            let ptr = embOutput.dataPointer.assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: ptr, count: totalElements))
        }
    }
}

enum ResNet34CoreMLError: Error, LocalizedError {
    case missingOutput
    case invalidModel

    var errorDescription: String? {
        switch self {
        case .missingOutput:
            return "CoreML model did not return 'embedding' output"
        case .invalidModel:
            return "CoreML model missing expected 'fbank_features' input"
        }
    }
}
