// NeMo-compatible mel filterbank extraction for Sortformer.
// Matches NeMo AudioToMelSpectrogramPreprocessor defaults:
//   16kHz, 80 mel bins, 25ms frames, 10ms shift, Hann window,
//   preemphasis 0.97, n_fft=512, power spectrum, per-feature normalization.

@preconcurrency import MLX
import MLXFFT
import Foundation

public struct NeMoFBank {
    public static let sampleRate: Int = 16000
    public static let numMelBins: Int = 80
    private static let windowSizeMs: Float = 25.0
    private static let windowStrideMs: Float = 10.0
    private static let preemphasis: Float = 0.97
    private static let nFFT: Int = 512
    private static let logEps: Float = 5.96e-08

    // Derived constants
    private static let winLength: Int = Int(Float(sampleRate) * windowSizeMs / 1000.0)  // 400
    private static let hopLength: Int = Int(Float(sampleRate) * windowStrideMs / 1000.0)  // 160
    private static let numFreqBins: Int = nFFT / 2 + 1  // 257 (includes DC)

    private static let hannWindow: MLXArray = {
        let n = MLXArray((0..<winLength).map { Float($0) })
        return 0.5 * (1.0 - cos(2 * Float.pi * n / Float(winLength - 1)))
    }()

    private static let frameOffsets: MLXArray =
        MLXArray((0..<winLength).map { Int32($0) })

    /// Mel filterbank loaded from NeMo reference (80, 257) transposed to (257, 80).
    /// Falls back to computed Slaney-normalized filterbank if file not found.
    private static let melFilterbank: MLXArray = {
        let path = "Models/nemo_mel_filterbank.npy"
        if FileManager.default.fileExists(atPath: path),
           let data = try? MLXArray.loadNpy(path: path) {
            return data.transposed()
        }
        return computeMelFilterbank().transposed()
    }()

    /// Compute NeMo-compatible mel features from audio waveform.
    /// - Parameter waveform: (samples,) float32 audio at 16kHz (unnormalized)
    /// - Returns: (80, T) float32 normalized log-mel features (NeMo layout: features-first)
    public static func compute(_ waveform: MLXArray) -> MLXArray {
        // Center padding: reflect-pad by n_fft//2 on both sides (matching NeMo center=True STFT)
        let padAmount = nFFT / 2  // 256
        let n = waveform.shape[0]
        guard n > padAmount else {
            return MLXArray.zeros([numMelBins, 0])
        }
        let padded = reflectPad(waveform, left: padAmount, right: padAmount)

        let numSamples = padded.shape[0]
        let numFrames = (numSamples - winLength) / hopLength + 1
        guard numFrames > 0 else {
            return MLXArray.zeros([numMelBins, 0])
        }

        // Extract frames using stride tricks
        let indices = MLXArray((0..<numFrames).map { Int32($0 * hopLength) })
        let frameIndices = expandedDimensions(indices, axis: 1) + expandedDimensions(frameOffsets, axis: 0)
        var frames = padded[frameIndices]  // (numFrames, winLength)

        // Preemphasis: y[n] = x[n] - 0.97 * x[n-1], y[0] = x[0] - 0.97 * x[0]
        let first = frames[0..., 0..<1]
        let rest = frames[0..., 1...] - preemphasis * frames[0..., 0..<(winLength - 1)]
        frames = concatenated([first - preemphasis * first, rest], axis: 1)

        // Hann window + FFT -> magnitude spectrum
        frames = frames * hannWindow
        let fftPadded = MLX.padded(frames, widths: [0, [0, nFFT - winLength]] as [IntOrPair])
        let spectrum = MLXFFT.rfft(fftPadded)  // (numFrames, 257) complex

        // Power spectrum (magnitude^2), NeMo: mag_power=2.0
        let powerSpec = abs(spectrum) ** 2  // (numFrames, 257)

        // Apply mel filterbank: (numFrames, 257) @ (257, 80) = (numFrames, 80)
        let melSpec = matmul(powerSpec, melFilterbank)

        // Log with guard: log(x + eps)
        let logMel = log(melSpec + logEps)

        // Transpose to NeMo layout: (numFrames, 80) -> (80, numFrames)
        let features = logMel.transposed()

        // Per-feature normalization: (x - mean) / std per mel bin
        return perFeatureNormalize(features)
    }

    /// Number of mel frames for a given audio sample count (with center padding).
    public static func numFrames(sampleCount: Int) -> Int {
        let padded = sampleCount + nFFT  // n_fft/2 padding on each side
        guard padded >= winLength else { return 0 }
        return (padded - winLength) / hopLength + 1
    }

    // MARK: - Private

    /// Per-feature normalization matching NeMo normalize_batch("per_feature").
    /// Input: (80, T), Output: (80, T) normalized.
    private static func perFeatureNormalize(_ x: MLXArray) -> MLXArray {
        // Mean per feature: (80, 1)
        let featureMean = mean(x, axis: 1, keepDims: true)
        let centered = x - featureMean
        // Std with Bessel correction (N-1 denominator)
        let numFrames = Float(x.shape[1])
        let variance = mean(centered * centered, axis: 1, keepDims: true) * numFrames / (numFrames - 1.0)
        let featureStd = sqrt(variance) + 1e-05  // NeMo CONSTANT
        return centered / featureStd
    }

    /// Compute mel filterbank matrix with Slaney normalization.
    /// Matches librosa.filters.mel(norm='slaney') / NeMo defaults.
    /// Returns: (80, 257) filterbank.
    private static func computeMelFilterbank() -> MLXArray {
        let lowFreq: Float = 0.0
        let highFreq = Float(sampleRate) / 2.0

        let lowMel = hzToMel(lowFreq)
        let highMel = hzToMel(highFreq)

        var melPoints = [Float](repeating: 0, count: numMelBins + 2)
        for i in 0..<(numMelBins + 2) {
            melPoints[i] = lowMel + Float(i) * (highMel - lowMel) / Float(numMelBins + 1)
        }

        var filters = [[Float]](repeating: [Float](repeating: 0, count: numFreqBins), count: numMelBins)
        for m in 0..<numMelBins {
            let fLeft = melToHz(melPoints[m])
            let fCenter = melToHz(melPoints[m + 1])
            let fRight = melToHz(melPoints[m + 2])

            for k in 0..<numFreqBins {
                let freq = Float(k) * Float(sampleRate) / Float(nFFT)
                if freq >= fLeft && freq <= fCenter && fCenter != fLeft {
                    filters[m][k] = (freq - fLeft) / (fCenter - fLeft)
                } else if freq > fCenter && freq <= fRight && fRight != fCenter {
                    filters[m][k] = (fRight - freq) / (fRight - fCenter)
                }
            }

            // Slaney normalization: divide by bandwidth (area normalization)
            let bandwidth = fRight - fLeft
            if bandwidth > 0 {
                let norm = 2.0 / bandwidth
                for k in 0..<numFreqBins {
                    filters[m][k] *= norm
                }
            }
        }

        return MLXArray(filters.flatMap { $0 }).reshaped([numMelBins, numFreqBins])
    }

    private static func hzToMel(_ hz: Float) -> Float {
        1127.0 * log(1.0 + hz / 700.0)
    }

    private static func melToHz(_ mel: Float) -> Float {
        700.0 * (exp(mel / 1127.0) - 1.0)
    }

    /// Reflect-pad a 1D array on both sides (matching torch.nn.functional.pad with mode='reflect').
    /// For [a,b,c,d,e] with left=2, right=2: result = [c,b, a,b,c,d,e, d,c]
    private static func reflectPad(_ x: MLXArray, left: Int, right: Int) -> MLXArray {
        // Left: take x[1..left] and reverse
        let leftSlice = x[1..<(left + 1)]
        var leftVals: [Float] = leftSlice.asArray(Float.self)
        leftVals.reverse()
        let leftPad = MLXArray(leftVals)

        // Right: take x[(n-1-right)..<(n-1)] and reverse
        let n = x.shape[0]
        let rightSlice = x[(n - 1 - right)..<(n - 1)]
        var rightVals: [Float] = rightSlice.asArray(Float.self)
        rightVals.reverse()
        let rightPad = MLXArray(rightVals)

        return concatenated([leftPad, x, rightPad], axis: 0)
    }
}

// MARK: - MLXArray NPY loading

extension MLXArray {
    /// Load a NumPy .npy file into an MLXArray.
    static func loadNpy(path: String) throws -> MLXArray {
        let url = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: url)

        // Parse .npy header
        guard data.count > 10,
              data[0] == 0x93, data[1] == 0x4E, data[2] == 0x55,
              data[3] == 0x4D, data[4] == 0x50, data[5] == 0x59 else {
            throw NSError(domain: "NeMoFBank", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Not a .npy file"])
        }

        let headerLen: Int
        if data[6] == 1 {  // Version 1.0
            headerLen = Int(data[8]) | (Int(data[9]) << 8)
        } else {  // Version 2.0+
            headerLen = Int(data[8]) | (Int(data[9]) << 8) |
                        (Int(data[10]) << 16) | (Int(data[11]) << 24)
        }

        let headerStart = data[6] == 1 ? 10 : 12
        let headerData = data[headerStart..<(headerStart + headerLen)]
        let header = String(data: headerData, encoding: .ascii) ?? ""

        // Parse shape from header
        let shape = parseNpyShape(header)
        let dataStart = headerStart + headerLen

        // Assume float32
        let floatData = data[dataStart...]
        let count = floatData.count / MemoryLayout<Float>.size
        let floats = floatData.withUnsafeBytes { ptr in
            Array(ptr.bindMemory(to: Float.self).prefix(count))
        }

        return MLXArray(floats).reshaped(shape.map { Int($0) })
    }

    private static func parseNpyShape(_ header: String) -> [Int32] {
        guard let shapeStart = header.range(of: "'shape': ("),
              let shapeEnd = header.range(of: ")", range: shapeStart.upperBound..<header.endIndex)
        else { return [Int32(0)] }

        let shapeStr = header[shapeStart.upperBound..<shapeEnd.lowerBound]
        return shapeStr.split(separator: ",")
            .compactMap { Int32($0.trimmingCharacters(in: .whitespaces)) }
    }
}
