// NeMo-compatible mel filterbank extraction for Sortformer v2.1.
// Matches NeMo AudioToMelSpectrogramPreprocessor config:
//   16kHz, 128 mel bins, 25ms frames, 10ms shift, Hann window,
//   preemphasis 0.97, n_fft=512, power spectrum, normalize=NA (no normalization).

import Accelerate
import Foundation

public struct NeMoFBank {
    public static let sampleRate: Int = 16000
    public static let numMelBins: Int = 128
    private static let windowSizeMs: Float = 25.0
    private static let windowStrideMs: Float = 10.0
    private static let preemphasisCoeff: Float = 0.97
    private static let nFFT: Int = 512
    private static let logEps: Float = 5.96e-08

    // Derived constants
    private static let winLength: Int = Int(Float(sampleRate) * windowSizeMs / 1000.0)  // 400
    private static let hopLength: Int = Int(Float(sampleRate) * windowStrideMs / 1000.0)  // 160
    private static let numFreqBins: Int = nFFT / 2 + 1  // 257 (includes DC)

    private static let hannWindow: [Float] = {
        var w = [Float](repeating: 0, count: winLength)
        vDSP_hann_window(&w, vDSP_Length(winLength), Int32(vDSP_HANN_NORM))
        return w
    }()

    /// FFT setup (reused across calls).
    nonisolated(unsafe) private static let fftSetup: vDSP.FFT<DSPSplitComplex> = {
        let log2n = vDSP_Length(log2(Float(nFFT)))
        return vDSP.FFT(log2n: log2n, radix: .radix2, ofType: DSPSplitComplex.self)!
    }()

    /// Mel filterbank loaded from NeMo reference (128, 257) transposed to (257, 128).
    /// Falls back to computed Slaney-normalized filterbank if file not found.
    private static let melFilterbank: [Float] = {
        let path = "Models/nemo_mel_filterbank_128.npy"
        if let (data, shape) = loadNpyFloats(path: path), shape == [128, 257] {
            // Transpose (128, 257) -> (257, 128)
            var transposed = [Float](repeating: 0, count: 257 * 128)
            for r in 0..<128 {
                for c in 0..<257 {
                    transposed[c * 128 + r] = data[r * 257 + c]
                }
            }
            return transposed
        }
        // Fallback: compute and transpose
        let fb = computeMelFilterbank()  // flat (128 * 257) row-major
        var transposed = [Float](repeating: 0, count: 257 * 128)
        for r in 0..<128 {
            for c in 0..<257 {
                transposed[c * 128 + r] = fb[r * 257 + c]
            }
        }
        return transposed
    }()

    /// Compute NeMo-compatible mel features from audio waveform.
    /// - Parameter waveform: float32 audio at 16kHz
    /// - Returns: flat (128 * T) log-mel features (features-first, no normalization)
    public static func compute(_ waveform: [Float]) -> [Float] {
        // Center padding: reflect-pad by n_fft//2 on both sides
        let padAmount = nFFT / 2  // 256
        let n = waveform.count
        guard n > padAmount else { return [] }
        let padded = reflectPad(waveform, left: padAmount, right: padAmount)

        let numSamples = padded.count
        let numFrames = (numSamples - winLength) / hopLength + 1
        guard numFrames > 0 else { return [] }

        // Extract frames, apply preemphasis + window, then FFT
        // Allocate split-complex buffers for FFT
        let halfN = nFFT / 2
        var realBuf = [Float](repeating: 0, count: halfN)
        var imagBuf = [Float](repeating: 0, count: halfN)

        // Power spectrum output: (numFrames, 257) row-major
        var powerSpec = [Float](repeating: 0, count: numFrames * numFreqBins)

        for f in 0..<numFrames {
            let start = f * hopLength

            // Extract frame with preemphasis: y[n] = x[n] - 0.97*x[n-1]
            var frame = [Float](repeating: 0, count: nFFT)
            frame[0] = padded[start] - preemphasisCoeff * padded[start]
            for i in 1..<winLength {
                frame[i] = padded[start + i] - preemphasisCoeff * padded[start + i - 1]
            }

            // Apply Hann window (only first winLength samples, rest is zero-padding)
            vDSP_vmul(frame, 1, hannWindow, 1, &frame, 1, vDSP_Length(winLength))

            // FFT: real input -> split complex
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

                    // Power spectrum: |X[k]|^2
                    // DC bin (k=0): real[0] is DC, imag[0] is Nyquist for packed format
                    let dstOffset = f * numFreqBins
                    powerSpec[dstOffset] = realPtr[0] * realPtr[0]  // DC
                    for k in 1..<halfN {
                        powerSpec[dstOffset + k] = realPtr[k] * realPtr[k] + imagPtr[k] * imagPtr[k]
                    }
                    powerSpec[dstOffset + halfN] = imagPtr[0] * imagPtr[0]  // Nyquist
                }
            }
        }

        // Apply mel filterbank: (numFrames, 257) @ (257, 128) = (numFrames, 128)
        var melSpec = [Float](repeating: 0, count: numFrames * numMelBins)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(numFrames), Int32(numMelBins), Int32(numFreqBins),
            1.0,
            powerSpec, Int32(numFreqBins),
            melFilterbank, Int32(numMelBins),
            0.0,
            &melSpec, Int32(numMelBins)
        )

        // Log with guard: log(x + eps)
        for i in 0..<melSpec.count {
            melSpec[i] = logf(melSpec[i] + logEps)
        }

        // Transpose: (numFrames, 128) -> (128, numFrames) features-first
        var features = [Float](repeating: 0, count: numMelBins * numFrames)
        for f in 0..<numFrames {
            for m in 0..<numMelBins {
                features[m * numFrames + f] = melSpec[f * numMelBins + m]
            }
        }

        return features
    }

    /// Number of mel frames for a given audio sample count (with center padding).
    public static func numFrames(sampleCount: Int) -> Int {
        let padded = sampleCount + nFFT  // n_fft/2 padding on each side
        guard padded >= winLength else { return 0 }
        return (padded - winLength) / hopLength + 1
    }

    // MARK: - Private

    /// Compute mel filterbank matrix with Slaney normalization.
    /// Returns flat (128 * 257) row-major filterbank.
    private static func computeMelFilterbank() -> [Float] {
        let lowFreq: Float = 0.0
        let highFreq = Float(sampleRate) / 2.0

        let lowMel = hzToMel(lowFreq)
        let highMel = hzToMel(highFreq)

        var melPoints = [Float](repeating: 0, count: numMelBins + 2)
        for i in 0..<(numMelBins + 2) {
            melPoints[i] = lowMel + Float(i) * (highMel - lowMel) / Float(numMelBins + 1)
        }

        var filters = [Float](repeating: 0, count: numMelBins * numFreqBins)
        for m in 0..<numMelBins {
            let fLeft = melToHz(melPoints[m])
            let fCenter = melToHz(melPoints[m + 1])
            let fRight = melToHz(melPoints[m + 2])

            for k in 0..<numFreqBins {
                let freq = Float(k) * Float(sampleRate) / Float(nFFT)
                var val: Float = 0
                if freq >= fLeft && freq <= fCenter && fCenter != fLeft {
                    val = (freq - fLeft) / (fCenter - fLeft)
                } else if freq > fCenter && freq <= fRight && fRight != fCenter {
                    val = (fRight - freq) / (fRight - fCenter)
                }

                // Slaney normalization
                let bandwidth = fRight - fLeft
                if bandwidth > 0 {
                    val *= 2.0 / bandwidth
                }
                filters[m * numFreqBins + k] = val
            }
        }
        return filters
    }

    private static func hzToMel(_ hz: Float) -> Float {
        1127.0 * logf(1.0 + hz / 700.0)
    }

    private static func melToHz(_ mel: Float) -> Float {
        700.0 * (expf(mel / 1127.0) - 1.0)
    }

    /// Reflect-pad a 1D array on both sides.
    /// For [a,b,c,d,e] with left=2, right=2: result = [c,b, a,b,c,d,e, d,c]
    private static func reflectPad(_ x: [Float], left: Int, right: Int) -> [Float] {
        let n = x.count
        var result = [Float](repeating: 0, count: left + n + right)
        // Left pad: x[1..left] reversed
        for i in 0..<left {
            result[i] = x[left - i]
        }
        // Center
        result.withUnsafeMutableBufferPointer { dst in
            x.withUnsafeBufferPointer { src in
                dst.baseAddress!.advanced(by: left)
                    .update(from: src.baseAddress!, count: n)
            }
        }
        // Right pad: x[(n-2)..(n-1-right)] reversed
        for i in 0..<right {
            result[left + n + i] = x[n - 2 - i]
        }
        return result
    }
}

// MARK: - NPY Loading

/// Load a NumPy .npy float32 file.
func loadNpyFloats(path: String) -> (data: [Float], shape: [Int])? {
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
          data.count > 10,
          data[0] == 0x93, data[1] == 0x4E, data[2] == 0x55,
          data[3] == 0x4D, data[4] == 0x50, data[5] == 0x59 else {
        return nil
    }

    let headerLen: Int
    let headerStart: Int
    if data[6] == 1 {  // Version 1.0
        headerLen = Int(data[8]) | (Int(data[9]) << 8)
        headerStart = 10
    } else {  // Version 2.0+
        headerLen = Int(data[8]) | (Int(data[9]) << 8) |
                    (Int(data[10]) << 16) | (Int(data[11]) << 24)
        headerStart = 12
    }

    let headerData = data[headerStart..<(headerStart + headerLen)]
    let header = String(data: headerData, encoding: .ascii) ?? ""

    // Parse shape
    guard let shapeStart = header.range(of: "'shape': ("),
          let shapeEnd = header.range(of: ")", range: shapeStart.upperBound..<header.endIndex)
    else { return nil }

    let shapeStr = header[shapeStart.upperBound..<shapeEnd.lowerBound]
    let shape = shapeStr.split(separator: ",")
        .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }

    let dataStart = headerStart + headerLen
    let floatData = data[dataStart...]
    let count = floatData.count / MemoryLayout<Float>.size
    let floats = floatData.withUnsafeBytes { ptr in
        Array(ptr.bindMemory(to: Float.self).prefix(count))
    }

    return (floats, shape)
}
