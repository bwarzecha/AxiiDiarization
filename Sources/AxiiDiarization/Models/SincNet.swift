// SincNet: Learnable sinc filterbank frontend for PyanNet.
// ParamSincFB -> Conv1d -> Conv1d, each with pool + norm + activation.
// Input: (B, 1, samples) raw waveform -> Output: (B, T, 60) features.

import MLX
import MLXNN
import Foundation

// MARK: - ParamSincFB

public class ParamSincFB: Module {
    let nFilters: Int
    let kernelSize: Int
    let convStride: Int
    let sampleRate: Float
    let minLowHz: Float
    let minBandHz: Float
    let cutoff: Int
    let halfKernel: Int

    @ParameterInfo(key: "low_hz_") var lowHz: MLXArray
    @ParameterInfo(key: "band_hz_") var bandHz: MLXArray

    // Non-learnable buffers
    let windowBuffer: MLXArray
    let nBuffer: MLXArray

    /// Cached precomputed filters (set after weight loading)
    var cachedFilters: MLXArray?

    public init(
        nFilters: Int = 80, kernelSize: Int = 251, stride: Int = 10,
        sampleRate: Float = 16000.0, minLowHz: Float = 50.0, minBandHz: Float = 50.0
    ) {
        self.nFilters = nFilters
        self.kernelSize = kernelSize
        self.convStride = stride
        self.sampleRate = sampleRate
        self.minLowHz = minLowHz
        self.minBandHz = minBandHz
        self.cutoff = nFilters / 2  // 40
        self.halfKernel = kernelSize / 2  // 125

        self._lowHz.wrappedValue = MLXArray.zeros([cutoff, 1])
        self._bandHz.wrappedValue = MLXArray.zeros([cutoff, 1])

        // Hamming window for left half
        var windowVals = [Float](repeating: 0, count: halfKernel)
        for i in 0..<halfKernel {
            windowVals[i] = 0.54 - 0.46 * cos(2 * Float.pi * Float(i) / Float(kernelSize - 1))
        }
        self.windowBuffer = MLXArray(windowVals)

        // Time indices: [-halfKernel, -halfKernel+1, ..., -1]
        var nVals = [Float](repeating: 0, count: halfKernel)
        for i in 0..<halfKernel {
            nVals[i] = 2 * Float.pi * Float(i - halfKernel) / sampleRate
        }
        self.nBuffer = MLXArray(nVals).reshaped([1, halfKernel])
    }

    /// Precompute and cache sinc filters. Call after loading weights.
    func precomputeFilters() {
        cachedFilters = computeFilters()
        eval(cachedFilters!)
    }

    private func computeFilters() -> MLXArray {
        let low = minLowHz + abs(lowHz)
        let high = clip(
            low + minBandHz + abs(bandHz),
            min: MLXArray(Float(0)),
            max: MLXArray(sampleRate / 2.0)
        )
        let band = squeezed(high - low, axis: 1)

        let ftLow = matmul(low, nBuffer)
        let ftHigh = matmul(high, nBuffer)

        let bpLeft = ((sin(ftHigh) - sin(ftLow)) / (nBuffer / 2)) * windowBuffer
        let bpCenter = 2 * expandedDimensions(band, axis: 1)
        let revIdx = MLXArray(Array(Swift.stride(from: Int32(halfKernel - 1), through: 0, by: -1)))
        let bpRight = bpLeft.take(revIdx, axis: 1)

        let bpLeftOdd = ((cos(ftLow) - cos(ftHigh)) / (nBuffer / 2)) * windowBuffer
        let bpCenterOdd = MLXArray.zeros([cutoff, 1])
        let bpRightOdd = -bpLeftOdd.take(revIdx, axis: 1)

        var bandPassCos = concatenated([bpLeft, bpCenter, bpRight], axis: 1)
        var bandPassSin = concatenated([bpLeftOdd, bpCenterOdd, bpRightOdd], axis: 1)

        let bandExpanded = 2 * expandedDimensions(band, axis: 1)
        bandPassCos = bandPassCos / bandExpanded
        bandPassSin = bandPassSin / bandExpanded

        var filters = concatenated([bandPassCos, bandPassSin], axis: 0)
        filters = expandedDimensions(filters, axis: -1)  // (80, 251, 1)
        return filters
    }

    public func callAsFunction(_ waveform: MLXArray) -> MLXArray {
        let filters = cachedFilters ?? computeFilters()

        // Input: (B, 1, samples) -> transpose to (B, samples, 1) for MLX conv1d
        let x = transposed(waveform, axes: [0, 2, 1])
        let out = conv1d(x, filters, stride: convStride)  // (B, T, 80)
        return out  // (B, T, 80) -- no final transpose
    }
}

// MARK: - SincNet

public class SincNet: Module {
    // swiftlint:disable:next identifier_name
    let wav_norm: InstanceNorm
    let sincfb: ParamSincFB
    let conv1: Conv1d
    let conv2: Conv1d
    let norm0: InstanceNorm
    let norm1: InstanceNorm
    let norm2: InstanceNorm

    public override init() {
        self.wav_norm = InstanceNorm(dimensions: 1, affine: true)
        self.sincfb = ParamSincFB(nFilters: 80, kernelSize: 251, stride: 10)
        self.conv1 = Conv1d(inputChannels: 80, outputChannels: 60, kernelSize: 5, stride: 1)
        self.conv2 = Conv1d(inputChannels: 60, outputChannels: 60, kernelSize: 5, stride: 1)
        self.norm0 = InstanceNorm(dimensions: 80, affine: true)
        self.norm1 = InstanceNorm(dimensions: 60, affine: true)
        self.norm2 = InstanceNorm(dimensions: 60, affine: true)
    }

    public func callAsFunction(_ waveform: MLXArray) -> MLXArray {
        // InstanceNorm on raw waveform: (B, 1, samples) -> (B, samples, 1)
        var x = transposed(waveform, axes: [0, 2, 1])
        x = wav_norm(x)
        x = transposed(x, axes: [0, 2, 1])  // back to (B, 1, samples)

        // Layer 0: SincFB outputs (B, T, 80) -- stay in (B, T, C) from here
        x = sincfb(x)              // (B, T, 80)
        x = abs(x)
        x = SincNet.maxPool1d(x, kernel: 3)
        x = norm0(x)
        x = leakyRelu(x)

        // Layer 1: Conv1d + pool + norm + activation (all (B, T, C))
        x = conv1(x)
        x = SincNet.maxPool1d(x, kernel: 3)
        x = norm1(x)
        x = leakyRelu(x)

        // Layer 2: Conv1d + pool + norm + activation (all (B, T, C))
        x = conv2(x)
        x = SincNet.maxPool1d(x, kernel: 3)
        x = norm2(x)
        x = leakyRelu(x)

        return x  // (B, T_out, 60)
    }

    /// Max pool over time dimension. x: (B, T, C) -> (B, T//kernel, C)
    static func maxPool1d(_ x: MLXArray, kernel: Int) -> MLXArray {
        let shape = x.shape
        let B = shape[0]
        let T = shape[1]
        let C = shape[2]
        let tTrimmed = (T / kernel) * kernel
        let trimmed = x[0..., 0..<tTrimmed, 0...]
        let reshaped = trimmed.reshaped([B, tTrimmed / kernel, kernel, C])
        return reshaped.max(axis: 2)
    }
}
