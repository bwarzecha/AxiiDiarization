// Audio loading (any format → 16kHz mono Float) and playback.

@preconcurrency import AVFoundation
import Foundation

@MainActor
@Observable
final class AudioService: NSObject {
    var currentTime: Double = 0
    var isPlaying = false
    var duration: Double = 0

    private var player: AVAudioPlayer?
    private var timer: Timer?

    // MARK: - Loading

    /// Load audio from any format (WAV/MP3/M4A/AIFF) and convert to 16kHz mono Float32.
    func loadAudio(url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let srcFormat = file.processingFormat
        let frameCount = AVAudioFrameCount(file.length)

        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16000,
            channels: 1,
            interleaved: false
        ) else {
            throw AudioError.formatError
        }

        guard let converter = AVAudioConverter(from: srcFormat, to: targetFormat) else {
            throw AudioError.converterError
        }

        // Read entire source file
        guard let srcBuffer = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: frameCount) else {
            throw AudioError.bufferError
        }
        try file.read(into: srcBuffer)

        // Calculate output frame count based on sample rate ratio
        let ratio = 16000.0 / srcFormat.sampleRate
        let outputFrames = AVAudioFrameCount(Double(frameCount) * ratio)
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outputFrames) else {
            throw AudioError.bufferError
        }

        var error: NSError?
        converter.convert(to: outBuffer, error: &error) { _, outStatus in
            outStatus.pointee = .haveData
            return srcBuffer
        }
        if let error { throw error }

        // Extract float samples
        guard let channelData = outBuffer.floatChannelData else {
            throw AudioError.bufferError
        }
        let count = Int(outBuffer.frameLength)
        let samples = Array(UnsafeBufferPointer(start: channelData[0], count: count))

        // Prepare player for original-quality playback
        player = try AVAudioPlayer(contentsOf: url)
        player?.prepareToPlay()
        duration = player?.duration ?? Double(count) / 16000.0
        currentTime = 0

        return samples
    }

    // MARK: - Playback

    func play() {
        player?.play()
        isPlaying = true
        startTimer()
    }

    func pause() {
        player?.pause()
        isPlaying = false
        stopTimer()
    }

    func togglePlayback() {
        if isPlaying { pause() } else { play() }
    }

    func seek(to time: Double) {
        let clamped = max(0, min(time, duration))
        player?.currentTime = clamped
        currentTime = clamped
    }

    // MARK: - Timer

    private func startTimer() {
        stopTimer()
        timer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, let player = self.player else { return }
                self.currentTime = player.currentTime
                if !player.isPlaying {
                    self.isPlaying = false
                    self.stopTimer()
                }
            }
        }
    }

    private func stopTimer() {
        timer?.invalidate()
        timer = nil
    }
}

enum AudioError: LocalizedError {
    case formatError
    case converterError
    case bufferError

    var errorDescription: String? {
        switch self {
        case .formatError: "Failed to create target audio format"
        case .converterError: "Failed to create audio converter"
        case .bufferError: "Failed to allocate audio buffer"
        }
    }
}
