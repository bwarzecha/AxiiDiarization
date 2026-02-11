// Kaldi-compatible mel filterbank extraction.
// Matches pyannote's WeSpeaker defaults:
//   16kHz, 80 mel bins, 25ms frames, 10ms shift, preemphasis 0.97

import Accelerate
import Foundation

public struct FBank {
    public static let sampleRate: Int = 16000
    public static let numMelBins: Int = 80
    public static let frameLengthMs: Float = 25.0
    public static let frameShiftMs: Float = 10.0
    public static let preemphasis: Float = 0.97
    public static let lowFreq: Float = 20.0

    // Derived constants
    private static let frameLength: Int = Int(Float(sampleRate) * frameLengthMs / 1000.0)  // 400
    private static let frameShiftSamples: Int = Int(Float(sampleRate) * frameShiftMs / 1000.0)  // 160
    private static let fftSize: Int = {
        var size = 1
        while size < frameLength { size *= 2 }
        return size  // 512
    }()

    private static let hammingWindow: [Float] = {
        var w = [Float](repeating: 0, count: frameLength)
        vDSP_hamm_window(&w, vDSP_Length(frameLength), 0)
        return w
    }()

    /// FFT setup (reused across calls).
    nonisolated(unsafe) private static let fftSetup: vDSP.FFT<DSPSplitComplex> = {
        let log2n = vDSP_Length(log2(Float(fftSize)))
        return vDSP.FFT(log2n: log2n, radix: .radix2, ofType: DSPSplitComplex.self)!
    }()

    private static let cachedMelFilters: [Float] = {
        let nyquist = Float(sampleRate) / 2.0
        return kaldiMelFilterbank(
            numMelBins: numMelBins, fftSize: fftSize,
            sampleRate: sampleRate, lowFreq: lowFreq, highFreq: nyquist
        )
    }()

    /// Compute mel filterbank features matching Kaldi/torchaudio.
    /// - Parameter waveform: float32 audio at 16kHz
    /// - Returns: flat (numFrames * 80) log-mel features (frames-first)
    public static func compute(_ waveform: [Float]) -> [Float] {
        // Scale by 2^15 (Kaldi convention)
        let scale: Float = Float(1 << 15)
        var scaled = [Float](repeating: 0, count: waveform.count)
        vDSP_vsmul(waveform, 1, [scale], &scaled, 1, vDSP_Length(waveform.count))

        let numSamples = scaled.count
        let numFrames = max(0, (numSamples - frameLength) / frameShiftSamples + 1)
        guard numFrames > 0 else { return [] }

        let halfN = fftSize / 2
        let numFFTBins = halfN  // Kaldi drops DC bin
        var realBuf = [Float](repeating: 0, count: halfN)
        var imagBuf = [Float](repeating: 0, count: halfN)

        // Power spectrum: (numFrames, fftSize/2) — no DC bin
        var powerSpec = [Float](repeating: 0, count: numFrames * numFFTBins)

        for f in 0..<numFrames {
            let start = f * frameShiftSamples

            // Extract frame with preemphasis
            var frame = [Float](repeating: 0, count: fftSize)
            frame[0] = scaled[start] - preemphasis * scaled[start]
            for i in 1..<frameLength {
                frame[i] = scaled[start + i] - preemphasis * scaled[start + i - 1]
            }

            // Apply Hamming window
            vDSP_vmul(frame, 1, hammingWindow, 1, &frame, 1, vDSP_Length(frameLength))

            // FFT
            realBuf.withUnsafeMutableBufferPointer { realPtr in
                imagBuf.withUnsafeMutableBufferPointer { imagPtr in
                    var splitComplex = DSPSplitComplex(
                        realp: realPtr.baseAddress!, imagp: imagPtr.baseAddress!
                    )
                    frame.withUnsafeBufferPointer { framePtr in
                        framePtr.baseAddress!.withMemoryRebound(
                            to: DSPComplex.self, capacity: halfN
                        ) { complexPtr in
                            vDSP_ctoz(complexPtr, 2, &splitComplex, 1, vDSP_Length(halfN))
                        }
                    }
                    fftSetup.forward(input: splitComplex, output: &splitComplex)

                    // Power spectrum (skip DC, Kaldi convention)
                    // k=1..halfN-1 from real/imag, Nyquist from imag[0]
                    let dstOffset = f * numFFTBins
                    for k in 1..<halfN {
                        powerSpec[dstOffset + k - 1] = realPtr[k] * realPtr[k] + imagPtr[k] * imagPtr[k]
                    }
                    powerSpec[dstOffset + halfN - 1] = imagPtr[0] * imagPtr[0]  // Nyquist
                }
            }
        }

        // Apply mel filterbank: (numFrames, fftSize/2) @ (numMelBins, fftSize/2)^T
        // cachedMelFilters is (numMelBins, numFFTBins) row-major
        var melEnergies = [Float](repeating: 0, count: numFrames * numMelBins)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            Int32(numFrames), Int32(numMelBins), Int32(numFFTBins),
            1.0,
            powerSpec, Int32(numFFTBins),
            cachedMelFilters, Int32(numFFTBins),
            0.0,
            &melEnergies, Int32(numMelBins)
        )

        // Floor and log
        for i in 0..<melEnergies.count {
            melEnergies[i] = logf(max(melEnergies[i], Float.leastNormalMagnitude))
        }

        return melEnergies
    }

    /// Compute centered fbank for the embedding model.
    /// - Parameter waveform: float32 audio
    /// - Returns: flat (numFrames * 80) centered features
    public static func computeCentered(_ waveform: [Float]) -> [Float] {
        let fb = compute(waveform)
        let numFrames = fb.count / numMelBins
        guard numFrames > 0 else { return [] }

        // Compute per-feature mean
        var means = [Float](repeating: 0, count: numMelBins)
        for f in 0..<numFrames {
            for m in 0..<numMelBins {
                means[m] += fb[f * numMelBins + m]
            }
        }
        let invN = 1.0 / Float(numFrames)
        for m in 0..<numMelBins { means[m] *= invN }

        // Subtract mean
        var centered = fb
        for f in 0..<numFrames {
            for m in 0..<numMelBins {
                centered[f * numMelBins + m] -= means[m]
            }
        }
        return centered
    }

    // MARK: - Private

    /// Build Kaldi-compatible mel filterbank.
    /// Returns flat (numMelBins * fftSize/2) row-major.
    static func kaldiMelFilterbank(
        numMelBins: Int, fftSize: Int,
        sampleRate: Int, lowFreq: Float, highFreq: Float
    ) -> [Float] {
        let numFFTBins = fftSize / 2

        let lowMel = hzToMel(lowFreq)
        let highMel = hzToMel(highFreq)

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

        var filters = [Float](repeating: 0, count: numMelBins * numFFTBins)
        for m in 0..<numMelBins {
            let fLeft = binPoints[m]
            let fCenter = binPoints[m + 1]
            let fRight = binPoints[m + 2]

            if fCenter != fLeft {
                for k in fLeft...fCenter {
                    filters[m * numFFTBins + k] = Float(k - fLeft) / Float(fCenter - fLeft)
                }
            }
            if fRight != fCenter {
                for k in fCenter...fRight {
                    filters[m * numFFTBins + k] = Float(fRight - k) / Float(fRight - fCenter)
                }
            }
        }
        return filters
    }

    static func hzToMel(_ hz: Float) -> Float {
        1127.0 * logf(1.0 + hz / 700.0)
    }

    static func melToHz(_ mel: Float) -> Float {
        700.0 * (expf(mel / 1127.0) - 1.0)
    }
}
