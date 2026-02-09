// PyanNet segmentation model: SincNet -> BiLSTM x4 -> Linear -> 7-class output.
// Input: (B, 1, samples) raw waveform at 16kHz
// Output: (B, T, 7) log-probabilities for powerset classes.

import MLX
import MLXNN

// MARK: - BiLSTMStack

public class BiLSTMStack: Module {
    let numLayers: Int
    let hiddenSize: Int
    // swiftlint:disable:next identifier_name
    let fwd_lstms: [LSTM]
    // swiftlint:disable:next identifier_name
    let bwd_lstms: [LSTM]

    public init(inputSize: Int = 60, hiddenSize: Int = 128, numLayers: Int = 4) {
        self.numLayers = numLayers
        self.hiddenSize = hiddenSize

        var fwd = [LSTM]()
        var bwd = [LSTM]()
        for i in 0..<numLayers {
            let inSize = i == 0 ? inputSize : hiddenSize * 2
            fwd.append(LSTM(inputSize: inSize, hiddenSize: hiddenSize, bias: true))
            bwd.append(LSTM(inputSize: inSize, hiddenSize: hiddenSize, bias: true))
        }
        self.fwd_lstms = fwd
        self.bwd_lstms = bwd
    }

    public func callAsFunction(_ input: MLXArray) -> MLXArray {
        var x = input
        for i in 0..<numLayers {
            let hFwd = fwd_lstms[i](x).0
            let timeLen = x.shape[1]
            let revIdx = MLXArray(Array(Swift.stride(from: Int32(timeLen - 1), through: 0, by: -1)))
            let xRev = x.take(revIdx, axis: 1)
            let hBwdRev = bwd_lstms[i](xRev).0
            let hBwd = hBwdRev.take(revIdx, axis: 1)
            x = concatenated([hFwd, hBwd], axis: -1)
        }
        return x
    }
}

// MARK: - PyanNet

public class PyanNet: Module {
    let sincnet: SincNet
    let lstm: BiLSTMStack
    let linear0: Linear
    let linear1: Linear
    let classifier: Linear

    public override init() {
        self.sincnet = SincNet()
        self.lstm = BiLSTMStack(inputSize: 60, hiddenSize: 128, numLayers: 4)
        self.linear0 = Linear(256, 128)
        self.linear1 = Linear(128, 128)
        self.classifier = Linear(128, 7)
    }

    public func callAsFunction(_ waveform: MLXArray) -> MLXArray {
        // SincNet: (B, 1, samples) -> (B, 60, T)
        var x = sincnet(waveform)

        // Permute for LSTM: (B, 60, T) -> (B, T, 60)
        x = transposed(x, axes: [0, 2, 1])

        // BiLSTM: (B, T, 60) -> (B, T, 256)
        x = lstm(x)

        // Feed-forward
        x = relu(linear0(x))
        x = relu(linear1(x))

        // Classifier
        x = classifier(x)

        // Log-softmax
        return log(softmax(x, axis: -1))
    }
}
