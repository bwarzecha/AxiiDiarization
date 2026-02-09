// Powerset mapping: 7-class probabilities -> per-speaker activations.
// Classes: silence, spk0, spk1, spk2, spk0+1, spk0+2, spk1+2

import MLX

public enum PowersetMapping {
    public static let numLocalSpeakers = 3

    // Which speakers are active for each of the 7 powerset classes
    static let classToSpeakers: [[Int]] = [
        [],      // 0: silence
        [0],     // 1: speaker 0
        [1],     // 2: speaker 1
        [2],     // 3: speaker 2
        [0, 1],  // 4: speaker 0 + 1
        [0, 2],  // 5: speaker 0 + 2
        [1, 2],  // 6: speaker 1 + 2
    ]

    /// Convert log-softmax output to per-speaker probabilities.
    /// - Parameter logProbs: (T, 7) log-probabilities
    /// - Returns: (T, 3) per-speaker probabilities
    public static func decode(_ logProbs: MLXArray) -> MLXArray {
        let probs = exp(logProbs)  // (T, 7)
        let numFrames = probs.shape[0]

        // Build mapping matrix (7, 3): for each class, which speakers are active
        var mapping = [[Float]](repeating: [Float](repeating: 0, count: numLocalSpeakers), count: 7)
        for (clsIdx, speakers) in classToSpeakers.enumerated() {
            for spk in speakers {
                mapping[clsIdx][spk] = 1.0
            }
        }
        let mappingMatrix = MLXArray(mapping.flatMap { $0 }).reshaped([7, numLocalSpeakers])

        // (T, 7) @ (7, 3) = (T, 3)
        return matmul(probs, mappingMatrix)
    }

    /// Binarize speaker probabilities at threshold 0.5.
    /// - Parameter probs: (T, 3) per-speaker probabilities
    /// - Returns: (T, 3) binary activations
    public static func binarize(_ probs: MLXArray, threshold: Float = 0.5) -> MLXArray {
        (probs .> threshold).asType(.float32)
    }
}
