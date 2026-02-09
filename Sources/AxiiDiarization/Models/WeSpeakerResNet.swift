// WeSpeaker ResNet34 speaker embedding model ported to mlx-swift.
// Input: (B, T, 80) fbank -> Output: (B, 256) speaker embeddings.

import MLX
import MLXNN
import Foundation

// MARK: - BasicBlock

public class BasicBlock: Module {
    static let expansion = 1

    let conv1: Conv2d
    let bn1: BatchNorm
    let conv2: Conv2d
    let bn2: BatchNorm
    let useShortcut: Bool
    // swiftlint:disable:next identifier_name
    let shortcut_conv: Conv2d
    // swiftlint:disable:next identifier_name
    let shortcut_bn: BatchNorm

    public init(inPlanes: Int, planes: Int, stride: Int = 1) {
        self.conv1 = Conv2d(
            inputChannels: inPlanes, outputChannels: planes,
            kernelSize: 3, stride: IntOrPair(stride), padding: 1, bias: false
        )
        self.bn1 = BatchNorm(featureCount: planes)
        self.conv2 = Conv2d(
            inputChannels: planes, outputChannels: planes,
            kernelSize: 3, stride: 1, padding: 1, bias: false
        )
        self.bn2 = BatchNorm(featureCount: planes)

        self.useShortcut = (stride != 1 || inPlanes != planes)
        // Always create (unused ones hold random weights, not loaded from file)
        self.shortcut_conv = Conv2d(
            inputChannels: inPlanes, outputChannels: planes,
            kernelSize: 1, stride: IntOrPair(stride), padding: 0, bias: false
        )
        self.shortcut_bn = BatchNorm(featureCount: planes)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var out = relu(bn1(conv1(x)))
        out = bn2(conv2(out))
        let sc: MLXArray = useShortcut ? shortcut_bn(shortcut_conv(x)) : x
        return relu(out + sc)
    }
}

// MARK: - ResNet34Embedding

public class ResNet34Embedding: Module {
    let featDim: Int
    let embedDim: Int

    let conv1: Conv2d
    let bn1: BatchNorm
    let layer1: [BasicBlock]
    let layer2: [BasicBlock]
    let layer3: [BasicBlock]
    let layer4: [BasicBlock]
    // swiftlint:disable:next identifier_name
    let seg_1: Linear

    public init(featDim: Int = 80, embedDim: Int = 256, mChannels: Int = 32) {
        self.featDim = featDim
        self.embedDim = embedDim

        self.conv1 = Conv2d(
            inputChannels: 1, outputChannels: mChannels,
            kernelSize: 3, stride: 1, padding: 1, bias: false
        )
        self.bn1 = BatchNorm(featureCount: mChannels)

        // Layers [3, 4, 6, 3]
        self.layer1 = (0..<3).map { _ in BasicBlock(inPlanes: mChannels, planes: mChannels, stride: 1) }
        self.layer2 = [BasicBlock(inPlanes: mChannels, planes: mChannels * 2, stride: 2)]
            + (0..<3).map { _ in BasicBlock(inPlanes: mChannels * 2, planes: mChannels * 2, stride: 1) }
        self.layer3 = [BasicBlock(inPlanes: mChannels * 2, planes: mChannels * 4, stride: 2)]
            + (0..<5).map { _ in BasicBlock(inPlanes: mChannels * 4, planes: mChannels * 4, stride: 1) }
        self.layer4 = [BasicBlock(inPlanes: mChannels * 4, planes: mChannels * 8, stride: 2)]
            + (0..<2).map { _ in BasicBlock(inPlanes: mChannels * 8, planes: mChannels * 8, stride: 1) }

        // TSTP pooling output: (feat_dim / 8) * mChannels * 8 * 2 = 5120
        let statsDim = (featDim / 8) * mChannels * 8  // 2560
        let poolOutDim = statsDim * 2  // 5120

        self.seg_1 = Linear(poolOutDim, embedDim)
    }

    public func callAsFunction(_ fbank: MLXArray, lengths: MLXArray? = nil) -> MLXArray {
        // (B, T, F) -> (B, F, T) -> (B, F, T, 1) NHWC with C=1
        var x = transposed(fbank, axes: [0, 2, 1])
        x = expandedDimensions(x, axis: -1)

        // Initial conv + BN + ReLU
        x = relu(bn1(conv1(x)))

        // Residual layers
        for block in layer1 { x = block(x) }
        for block in layer2 { x = block(x) }
        for block in layer3 { x = block(x) }
        for block in layer4 { x = block(x) }

        // x: (B, F/8, T/8, 256) NHWC
        // TSTP: transpose to (B, time, channels, freq), flatten channels*freq
        let shape = x.shape
        let batch = shape[0]
        let time = shape[2]
        let channels = shape[3]
        let freq = shape[1]

        x = transposed(x, axes: [0, 2, 3, 1])  // (B, time, channels, freq)
        x = x.reshaped([batch, time, channels * freq])  // (B, time, 2560)

        // Statistics pooling: mean + std over time
        let stats: MLXArray
        if let lengths = lengths {
            // Masked TSTP: exclude padded time steps from statistics
            let timeIdx = MLXArray(Array(0..<Int32(time)))  // (time,)
            let mask = timeIdx .< expandedDimensions(lengths, axis: 1)  // (B, time)
            let maskF = expandedDimensions(mask.asType(.float32), axis: 2)  // (B, time, 1)
            let lens = expandedDimensions(lengths.asType(.float32), axis: 1)  // (B, 1)

            let maskedSum = sum(x * maskF, axis: 1)  // (B, 2560)
            let meanVal = maskedSum / lens
            let diff = x - expandedDimensions(meanVal, axis: 1)
            let maskedVarSum = sum(diff * diff * maskF, axis: 1)  // (B, 2560)
            let stdVal = sqrt(maskedVarSum / lens + 1e-7)
            stats = concatenated([meanVal, stdVal], axis: 1)  // (B, 5120)
        } else {
            let meanVal = mean(x, axis: 1)  // (B, 2560)
            let variance = MLX.variance(x, axis: 1)
            let stdVal = sqrt(variance + 1e-7)  // (B, 2560)
            stats = concatenated([meanVal, stdVal], axis: 1)  // (B, 5120)
        }

        return seg_1(stats)  // (B, 256)
    }
}
