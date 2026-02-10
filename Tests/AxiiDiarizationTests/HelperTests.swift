// Tests for pipeline helper functions: activationsToSegments, maskAudio.

import Testing
@testable import AxiiDiarization

@Suite("Pipeline Helpers")
struct HelperTests {

    // MARK: - activationsToSegments

    @Test("Single speaker active for full duration")
    func singleSpeakerFull() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])]
        // 10 frames, all active for speaker 0
        let activations = [[Double]](repeating: [1.0], count: 10)
        let segments = DiarizationPipeline.activationsToSegments(
            activations: activations, speakers: speakers,
            frameShift: 0.1, duration: 1.0
        )
        #expect(segments.count == 1)
        #expect(segments[0].speaker.label == "SPEAKER_00")
        #expect(abs(segments[0].start) < 1e-5)
        #expect(abs(segments[0].end - 1.0) < 1e-5)
    }

    @Test("No active frames produces no segments")
    func noActive() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])]
        let activations = [[Double]](repeating: [0.0], count: 10)
        let segments = DiarizationPipeline.activationsToSegments(
            activations: activations, speakers: speakers,
            frameShift: 0.1, duration: 1.0
        )
        #expect(segments.isEmpty)
    }

    @Test("Two speakers produce interleaved segments")
    func twoSpeakers() {
        let speakers = [
            Speaker(label: "SPEAKER_00", embedding: [1, 0, 0]),
            Speaker(label: "SPEAKER_01", embedding: [0, 1, 0]),
        ]
        // Speaker 0 active for frames 0-4, speaker 1 for frames 5-9
        var activations = [[Double]]()
        for i in 0..<10 {
            if i < 5 {
                activations.append([1.0, 0.0])
            } else {
                activations.append([0.0, 1.0])
            }
        }
        let segments = DiarizationPipeline.activationsToSegments(
            activations: activations, speakers: speakers,
            frameShift: 0.1, duration: 1.0
        )
        #expect(segments.count == 2)
        // Sorted by start time
        #expect(segments[0].speaker.label == "SPEAKER_00")
        #expect(segments[1].speaker.label == "SPEAKER_01")
    }

    @Test("Short segments below minSegmentDuration are dropped")
    func shortSegmentsDropped() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])]
        // Single frame at 0.01s shift = 0.01s duration, below 0.1s min
        let activations: [[Double]] = [[1.0]]
        let segments = DiarizationPipeline.activationsToSegments(
            activations: activations, speakers: speakers,
            frameShift: 0.01, duration: 0.01
        )
        #expect(segments.isEmpty)
    }

    @Test("Segment end is clamped to duration")
    func segmentClampedToDuration() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])]
        let activations = [[Double]](repeating: [1.0], count: 20)
        let duration = 1.5
        let segments = DiarizationPipeline.activationsToSegments(
            activations: activations, speakers: speakers,
            frameShift: 0.1, duration: duration
        )
        #expect(segments.count == 1)
        #expect(segments[0].end <= duration + 1e-5)
    }

    @Test("Multiple gaps create multiple segments")
    func multipleGaps() {
        let speakers = [Speaker(label: "SPEAKER_00", embedding: [1, 0, 0])]
        // Active: 0-4, gap: 5-6, active: 7-14, gap: 15-16, active: 17-24
        var activations = [[Double]]()
        for i in 0..<25 {
            let active = (i < 5) || (i >= 7 && i < 15) || (i >= 17)
            activations.append([active ? 1.0 : 0.0])
        }
        let segments = DiarizationPipeline.activationsToSegments(
            activations: activations, speakers: speakers,
            frameShift: 0.1, duration: 2.5
        )
        #expect(segments.count == 3)
    }

    @Test("Overlapping speakers produce concurrent segments")
    func overlappingSpeakers() {
        let speakers = [
            Speaker(label: "SPEAKER_00", embedding: [1, 0, 0]),
            Speaker(label: "SPEAKER_01", embedding: [0, 1, 0]),
        ]
        // Both speakers active for all 10 frames
        let activations = [[Double]](repeating: [1.0, 1.0], count: 10)
        let segments = DiarizationPipeline.activationsToSegments(
            activations: activations, speakers: speakers,
            frameShift: 0.1, duration: 1.0
        )
        #expect(segments.count == 2)
        let labels = Set(segments.map { $0.speaker.label })
        #expect(labels == ["SPEAKER_00", "SPEAKER_01"])
    }

    // MARK: - maskAudio

    @Test("All frames active returns full audio")
    func maskAllActive() {
        let audio: [Float] = [1, 2, 3, 4, 5, 6, 7, 8]
        let mask: [Float] = [1, 1]
        let result = DiarizationPipeline.maskAudio(
            audio: audio, frameMask: mask, frameShift: 0.00025  // 4 samples per frame at 16kHz
        )
        #expect(result.count == 8)
    }

    @Test("No frames active returns empty")
    func maskNoneActive() {
        let audio: [Float] = [1, 2, 3, 4, 5, 6, 7, 8]
        let mask: [Float] = [0, 0]
        let result = DiarizationPipeline.maskAudio(
            audio: audio, frameMask: mask, frameShift: 0.00025
        )
        #expect(result.isEmpty)
    }

    @Test("Partial mask returns only active frames' audio")
    func maskPartial() {
        // 16 samples, 4 frames of 4 samples each
        let audio: [Float] = Array(1...16).map { Float($0) }
        let mask: [Float] = [1, 0, 1, 0]
        let result = DiarizationPipeline.maskAudio(
            audio: audio, frameMask: mask, frameShift: 0.00025
        )
        // Frame 0: samples 0-3, frame 2: samples 8-11
        #expect(result.count == 8)
        #expect(result[0] == 1)
        #expect(result[4] == 9)
    }
}
