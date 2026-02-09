// Kaldi-compatible mel filterbank extraction.
// Matches pyannote's WeSpeaker defaults:
//   16kHz, 80 mel bins, 25ms frames, 10ms shift, preemphasis 0.97

@preconcurrency import MLX
import MLXFFT
import Foundation

public struct FBank {
    public static let sampleRate: Int = 16000
    public static let numMelBins: Int = 80
    public static let frameLengthMs: Float = 25.0
    public static let frameShiftMs: Float = 10.0
    public static let preemphasis: Float = 0.97
    public static let lowFreq: Float = 20.0

    // Derived constants (computed once from the statics above)
    private static let frameLength: Int = Int(Float(sampleRate) * frameLengthMs / 1000.0)  // 400
    private static let frameShiftSamples: Int = Int(Float(sampleRate) * frameShiftMs / 1000.0)  // 160
    private static let fftSize: Int = {
        var size = 1
        while size < frameLength { size *= 2 }
        return size  // 512
    }()

    private static let hammingWindow: MLXArray = {
        let n = MLXArray((0..<frameLength).map { Float($0) })
        return 0.54 - 0.46 * cos(2 * Float.pi * n / Float(frameLength - 1))
    }()

    private static let frameOffsets: MLXArray =
        MLXArray((0..<frameLength).map { Int32($0) })

    private static let cachedMelFilters: MLXArray = {
        let nyquist = Float(sampleRate) / 2.0
        return kaldiMelFilterbank(
            numMelBins: numMelBins, fftSize: fftSize,
            sampleRate: sampleRate, lowFreq: lowFreq, highFreq: nyquist
        )
    }()

    /// Compute mel filterbank features matching Kaldi/torchaudio.
    /// - Parameter waveform: (samples,) float32 audio at 16kHz
    /// - Returns: (numFrames, 80) float32 log-mel features
    public static func compute(_ waveform: MLXArray) -> MLXArray {
        let scaled = waveform * Float(1 << 15)

        let numSamples = scaled.shape[0]
        let numFrames = max(0, (numSamples - frameLength) / frameShiftSamples + 1)
        guard numFrames > 0 else {
            return MLXArray.zeros([0, numMelBins])
        }

        // Extract frames using stride tricks
        let indices = MLXArray((0..<numFrames).map { Int32($0 * frameShiftSamples) })
        // frameIndices: (numFrames, frameLength)
        let frameIndices = expandedDimensions(indices, axis: 1) + expandedDimensions(frameOffsets, axis: 0)
        var frames = scaled[frameIndices]  // (numFrames, frameLength)

        // Preemphasis
        let firstSample = frames[0..., 0..<1]
        let restOriginal = frames[0..., 1...]
        let restPrevious = frames[0..., 0..<(frameLength - 1)]
        frames = concatenated([
            firstSample - preemphasis * firstSample,
            restOriginal - preemphasis * restPrevious
        ], axis: 1)

        // Apply window + FFT -> power spectrum
        frames = frames * hammingWindow
        let padded = MLX.padded(frames, widths: [0, [0, fftSize - frameLength]] as [IntOrPair])
        let spectrum = MLXFFT.rfft(padded)  // (numFrames, fftSize/2 + 1)
        let specNoDC = spectrum[0..., 1..<(fftSize / 2 + 1)]  // (numFrames, fftSize/2)
        let powerSpectrum = abs(specNoDC) ** 2

        // Apply mel filterbank: (numFrames, fftSize/2) @ (numMelBins, fftSize/2).T = (numFrames, numMelBins)
        var melEnergies = matmul(powerSpectrum, cachedMelFilters.transposed())
        melEnergies = MLX.maximum(melEnergies, MLXArray(Float.leastNormalMagnitude))

        return log(melEnergies)
    }

    /// Compute centered fbank for the embedding model.
    /// - Parameter waveform: (samples,) float32 audio
    /// - Returns: (1, numFrames, 80) centered features
    public static func computeCentered(_ waveform: MLXArray) -> MLXArray {
        let fb = compute(waveform)
        let centered = fb - mean(fb, axis: 0, keepDims: true)
        return expandedDimensions(centered, axis: 0)
    }

    // MARK: - Private

    /// Build Kaldi-compatible mel filterbank.
    /// - Returns: (numMelBins, fftSize/2) filterbank matrix
    static func kaldiMelFilterbank(
        numMelBins: Int, fftSize: Int,
        sampleRate: Int, lowFreq: Float, highFreq: Float
    ) -> MLXArray {
        let numFFTBins = fftSize / 2

        let lowMel = hzToMel(lowFreq)
        let highMel = hzToMel(highFreq)

        // Linearly spaced mel points
        var melPoints = [Float](repeating: 0, count: numMelBins + 2)
        for i in 0..<(numMelBins + 2) {
            melPoints[i] = lowMel + Float(i) * (highMel - lowMel) / Float(numMelBins + 1)
        }

        // Convert to Hz then to FFT bin indices (Kaldi convention: shift by -1 to skip DC)
        var binPoints = [Int](repeating: 0, count: numMelBins + 2)
        for i in 0..<(numMelBins + 2) {
            let hz = melToHz(melPoints[i])
            let bin = Int((hz * Float(fftSize) / Float(sampleRate)).rounded()) - 1
            binPoints[i] = max(0, min(bin, numFFTBins - 1))
        }

        // Build triangular filters
        var filters = [[Float]](repeating: [Float](repeating: 0, count: numFFTBins), count: numMelBins)
        for m in 0..<numMelBins {
            let fLeft = binPoints[m]
            let fCenter = binPoints[m + 1]
            let fRight = binPoints[m + 2]

            if fCenter != fLeft {
                for k in fLeft...fCenter {
                    filters[m][k] = Float(k - fLeft) / Float(fCenter - fLeft)
                }
            }
            if fRight != fCenter {
                for k in fCenter...fRight {
                    filters[m][k] = Float(fRight - k) / Float(fRight - fCenter)
                }
            }
        }

        return MLXArray(filters.flatMap { $0 }).reshaped([numMelBins, numFFTBins])
    }

    static func hzToMel(_ hz: Float) -> Float {
        1127.0 * log(1.0 + hz / 700.0)
    }

    static func melToHz(_ mel: Float) -> Float {
        700.0 * (exp(mel / 1127.0) - 1.0)
    }
}
