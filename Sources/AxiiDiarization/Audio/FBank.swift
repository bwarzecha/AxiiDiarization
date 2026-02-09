// Kaldi-compatible mel filterbank extraction.
// Matches pyannote's WeSpeaker defaults:
//   16kHz, 80 mel bins, 25ms frames, 10ms shift, preemphasis 0.97

import MLX
import MLXFFT
import Foundation

public struct FBank {
    public static let sampleRate: Int = 16000
    public static let numMelBins: Int = 80
    public static let frameLengthMs: Float = 25.0
    public static let frameShiftMs: Float = 10.0
    public static let preemphasis: Float = 0.97
    public static let lowFreq: Float = 20.0

    /// Compute mel filterbank features matching Kaldi/torchaudio.
    /// - Parameter waveform: (samples,) float32 audio at 16kHz
    /// - Returns: (numFrames, 80) float32 log-mel features
    public static func compute(_ waveform: MLXArray) -> MLXArray {
        let scaled = waveform * Float(1 << 15)

        let frameLength = Int(Float(sampleRate) * frameLengthMs / 1000.0)  // 400
        let frameShift = Int(Float(sampleRate) * frameShiftMs / 1000.0)    // 160

        var fftSize = 1
        while fftSize < frameLength { fftSize *= 2 }  // 512

        let numSamples = scaled.shape[0]
        let numFrames = max(0, (numSamples - frameLength) / frameShift + 1)
        guard numFrames > 0 else {
            return MLXArray.zeros([0, numMelBins])
        }

        // Hamming window
        let n = MLXArray(Array(0..<frameLength).map { Float($0) })
        let window = 0.54 - 0.46 * cos(2 * Float.pi * n / Float(frameLength - 1))

        // Build mel filterbank matrix
        let nyquist = Float(sampleRate) / 2.0
        let melFilters = kaldiMelFilterbank(
            numMelBins: numMelBins, fftSize: fftSize,
            sampleRate: sampleRate, lowFreq: lowFreq, highFreq: nyquist
        )

        // Extract frames using stride tricks
        let indices = MLXArray(Array(0..<numFrames).map { $0 * frameShift })
        let offsets = MLXArray(Array(0..<frameLength).map { $0 })
        // frameIndices: (numFrames, frameLength)
        let frameIndices = expandedDimensions(indices, axis: 1) + expandedDimensions(offsets, axis: 0)
        var frames = scaled[frameIndices]  // (numFrames, frameLength)

        // Preemphasis: frame[0] -= preemph * frame[0], frame[n] -= preemph * frame[n-1]
        let firstSample = frames[0..., 0..<1]
        let restOriginal = frames[0..., 1...]
        let restPrevious = frames[0..., 0..<(frameLength - 1)]
        let preemphFirst = firstSample - FBank.preemphasis * firstSample
        let preemphRest = restOriginal - FBank.preemphasis * restPrevious
        frames = concatenated([preemphFirst, preemphRest], axis: 1)

        // Apply window
        frames = frames * window

        // FFT -> power spectrum (skip DC, take bins 1..fftSize/2)
        let padded = MLX.padded(frames, widths: [0, [0, fftSize - frameLength]] as [IntOrPair])
        let spectrum = MLXFFT.rfft(padded)  // (numFrames, fftSize/2 + 1)
        let specNoDC = spectrum[0..., 1..<(fftSize / 2 + 1)]  // (numFrames, fftSize/2)
        let powerSpectrum = abs(specNoDC) ** 2

        // Apply mel filterbank: (numFrames, fftSize/2) @ (fftSize/2, numMelBins)
        var melEnergies = matmul(powerSpectrum, melFilters.transposed())
        // melFilters is (numMelBins, fftSize/2), so transpose for @ to work
        // Actually: (numFrames, fftSize/2) @ (numMelBins, fftSize/2).T = (numFrames, numMelBins)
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
