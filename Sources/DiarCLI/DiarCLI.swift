// CLI entry point for diarization pipeline.
// Commands: embed, segment, run

import ArgumentParser
import AxiiDiarization
import MLX
import Foundation

@main
struct DiarCLI: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "diar-cli",
        abstract: "Speaker diarization CLI using MLX",
        subcommands: [Embed.self, Segment.self, Run.self]
    )
}

// MARK: - Embed Command

struct Embed: ParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Extract 256-dim speaker embedding from audio"
    )

    @Argument(help: "Path to WAV audio file (16kHz mono)")
    var audioPath: String

    @Option(name: .long, help: "Path to ResNet34 weights (.safetensors) for MLX backend")
    var weights: String = "Models/wespeaker_resnet34.safetensors"

    @Option(name: .long, help: "Path to ResNet34 CoreML model (.mlpackage). If provided, uses CoreML instead of MLX.")
    var embModel: String?

    @Flag(name: .long, help: "Output raw embedding as space-separated floats (for scripting)")
    var raw: Bool = false

    func run() throws {
        let audio = try loadAudio(path: audioPath)
        if !raw {
            print("Loaded audio: \(audio.count) samples (\(String(format: "%.1f", Double(audio.count) / 16000.0))s)")
        }

        let fbank = FBank.computeCentered(MLXArray(audio))
        eval(fbank)

        let values: [Float]
        if let coremlPath = embModel {
            let coreml = try ResNet34CoreML(modelPath: coremlPath)
            let fbankFlat: [Float] = fbank[0].asArray(Float.self)
            let numFrames = fbank.shape[1]
            values = try coreml.predict(melFeatures: fbankFlat, melFrameCount: numFrames)
        } else {
            let model = ResNet34Embedding()
            try WeightLoader.load(path: weights, into: model)
            let embedding = model(fbank)
            eval(embedding)
            values = embedding[0].asArray(Float.self)
        }

        if raw {
            print(values.map { String(format: "%.8f", $0) }.joined(separator: " "))
        } else {
            print("Embedding (\(values.count)-dim):")
            let formatted = values.prefix(10).map { String(format: "%.6f", $0) }.joined(separator: ", ")
            print("  [\(formatted), ...]")
            let norm = sqrt(values.reduce(0) { $0 + $1 * $1 })
            print("  L2 norm: \(String(format: "%.6f", norm))")
        }
    }
}

// MARK: - Segment Command

struct Segment: ParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Run segmentation model on audio"
    )

    @Argument(help: "Path to WAV audio file (16kHz mono)")
    var audioPath: String

    @Option(name: .long, help: "Path to PyanNet weights (.safetensors)")
    var weights: String = "Models/segmentation_pyannet.safetensors"

    func run() throws {
        let audio = try loadAudio(path: audioPath)
        print("Loaded audio: \(audio.count) samples (\(String(format: "%.1f", Double(audio.count) / 16000.0))s)")

        let model = PyanNet()
        try WeightLoader.load(path: weights, into: model)

        // Process first 10s chunk
        let windowSamples = min(audio.count, 160000)
        var chunk = [Float](repeating: 0, count: 160000)
        for i in 0..<windowSamples { chunk[i] = audio[i] }

        let waveform = MLXArray(chunk).reshaped([1, 1, 160000])
        let logits = model(waveform)
        eval(logits)
        print("Segmentation output shape: \(logits.shape)")

        let probs = PowersetMapping.decode(logits[0])
        let binarized = PowersetMapping.binarize(probs)
        eval(probs, binarized)

        let numFrames = probs.shape[0]
        print("Frames: \(numFrames)")

        // Print first 20 frames
        let probsFlat: [Float] = probs.reshaped([-1]).asArray(Float.self)
        let binFlat: [Float] = binarized.reshaped([-1]).asArray(Float.self)
        for f in 0..<min(20, numFrames) {
            let time = String(format: "%.2f", Double(f) * 10.0 / Double(numFrames))
            let p0 = String(format: "%.3f", probsFlat[f * 3])
            let p1 = String(format: "%.3f", probsFlat[f * 3 + 1])
            let p2 = String(format: "%.3f", probsFlat[f * 3 + 2])
            let b0 = Int(binFlat[f * 3])
            let b1 = Int(binFlat[f * 3 + 1])
            let b2 = Int(binFlat[f * 3 + 2])
            print("  \(time)s: probs=[\(p0), \(p1), \(p2)] active=[\(b0), \(b1), \(b2)]")
        }
    }
}

// MARK: - Run Command

struct Run: ParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Run full diarization pipeline"
    )

    @Argument(help: "Path to WAV audio file (16kHz mono)")
    var audioPath: String

    @Option(name: .long, help: "Path to PyanNet segmentation weights (default backend)")
    var segWeights: String = "Models/segmentation_pyannet.safetensors"

    @Option(name: .long, help: "Path to Sortformer CoreML model (.mlpackage). If provided, uses Sortformer instead of PyanNet.")
    var sortformerModel: String?

    @Option(name: .long, help: "Path to embedding weights (.safetensors) for MLX backend")
    var embWeights: String = "Models/wespeaker_resnet34.safetensors"

    @Option(name: .long, help: "Path to ResNet34 CoreML model (.mlpackage). If provided, uses CoreML for embeddings.")
    var embModel: String?

    @Option(name: .long, help: "Sortformer sliding window duration in seconds (default: 30)")
    var windowDuration: Double = 30.0

    @Flag(name: .long, help: "Print detailed debug info for each pipeline stage")
    var verbose: Bool = false

    func run() throws {
        let audio = try loadAudio(path: audioPath)
        let duration = Double(audio.count) / 16000.0
        print("Loaded audio: \(audio.count) samples (\(String(format: "%.1f", duration))s)")

        let pipeline: DiarizationPipeline
        if let sfPath = sortformerModel {
            let embInfo: String
            if embModel != nil {
                embInfo = "CoreML"
            } else {
                embInfo = "MLX"
            }
            print("Using Sortformer backend (CoreML seg, \(embInfo) emb, window=\(String(format: "%.0f", windowDuration))s)")
            pipeline = try DiarizationPipeline(
                sortformerModelPath: sfPath,
                embWeightsPath: embModel == nil ? embWeights : nil,
                embModelPath: embModel,
                windowDuration: windowDuration
            )
        } else {
            print("Using PyanNet backend (MLX)")
            pipeline = try DiarizationPipeline(
                segWeightsPath: segWeights, embWeightsPath: embWeights
            )
        }
        pipeline.verbose = verbose

        let segments = pipeline.run(audio: audio)
        print("\nDiarization result (\(segments.count) segments):")
        for seg in segments {
            print("  \(seg.speaker): \(String(format: "%.1f", seg.start))s - \(String(format: "%.1f", seg.end))s")
        }
    }
}

// MARK: - Audio Loading

func loadAudio(path: String) throws -> [Float] {
    let url = URL(fileURLWithPath: path)
    let data = try Data(contentsOf: url)

    guard data.count > 44 else {
        throw ValidationError("File too small to be a valid WAV file")
    }

    let riff = String(data: data[0..<4], encoding: .ascii)
    guard riff == "RIFF" else {
        throw ValidationError("Not a valid WAV file (missing RIFF header)")
    }

    // Safe little-endian reads (no alignment requirements)
    func readUInt32(_ d: Data, _ offset: Int) -> UInt32 {
        UInt32(d[offset]) | UInt32(d[offset+1]) << 8
            | UInt32(d[offset+2]) << 16 | UInt32(d[offset+3]) << 24
    }
    func readInt16(_ d: Data, _ offset: Int) -> Int16 {
        Int16(bitPattern: UInt16(d[offset]) | UInt16(d[offset+1]) << 8)
    }

    // Find "data" chunk
    var offset = 12
    var dataStart = 0
    var dataSize = 0
    while offset < data.count - 8 {
        let chunkID = String(data: data[offset..<(offset + 4)], encoding: .ascii)
        let chunkSize = Int(readUInt32(data, offset + 4))
        if chunkID == "data" {
            dataStart = offset + 8
            dataSize = chunkSize
            break
        }
        offset += 8 + chunkSize
        if chunkSize % 2 != 0 { offset += 1 }
    }

    guard dataStart > 0 else {
        throw ValidationError("No data chunk found in WAV file")
    }

    let numSamples = min(dataSize / 2, (data.count - dataStart) / 2)
    var samples = [Float](repeating: 0, count: numSamples)
    for i in 0..<numSamples {
        samples[i] = Float(readInt16(data, dataStart + i * 2)) / 32768.0
    }

    return samples
}
