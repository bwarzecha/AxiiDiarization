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
        subcommands: [Embed.self, Segment.self, Run.self, Profile.self]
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

    @Option(name: .long, help: "Path to speaker profiles JSON file for matching")
    var profiles: String?

    @Flag(name: .long, help: "Print detailed debug info for each pipeline stage")
    var verbose: Bool = false

    func run() throws {
        let audio = try loadAudio(path: audioPath)
        let duration = Double(audio.count) / 16000.0
        print("Loaded audio: \(audio.count) samples (\(String(format: "%.1f", duration))s)")

        let pipeline: DiarizationPipeline
        if let sfPath = sortformerModel {
            let embInfo = embModel != nil ? "CoreML" : "MLX"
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

        let result = pipeline.run(audio: audio)

        // Save speaker embeddings for `profile set` to reference
        let lastRun = LastRunData(speakers: result.speakers.map {
            LastRunSpeaker(label: $0.label, embedding: $0.embedding)
        })
        let lastRunPath = NSTemporaryDirectory() + "diar_last_run.json"
        let lastRunData = try JSONEncoder().encode(lastRun)
        try lastRunData.write(to: URL(fileURLWithPath: lastRunPath))

        // Profile matching
        var matchedNames = [String: String]()  // speaker label -> profile name
        if let profilesPath = profiles {
            let loadedProfiles = try CLIProfile.load(from: profilesPath)
            if !loadedProfiles.isEmpty {
                let matches = SpeakerMatcher.match(
                    speakers: result.speakers, against: loadedProfiles
                )
                let matched = matches.filter { $0.profile != nil }
                print("\n\(result.speakers.count) speakers detected, \(matched.count) matched to profiles")
                for match in matches where match.profile != nil {
                    let name = match.profile!.name
                    matchedNames[match.speaker.label] = name
                    print("  \(match.speaker.label) → \(name) (confidence: \(String(format: "%.3f", match.confidence)))")
                }
            }
        }

        print("\nDiarization result (\(result.segments.count) segments, \(result.speakers.count) speakers):")
        for seg in result.segments {
            let displayName = matchedNames[seg.speaker.label] ?? seg.speaker.label
            print("  \(displayName): \(String(format: "%.1f", seg.start))s - \(String(format: "%.1f", seg.end))s")
        }
    }
}

// MARK: - Profile Command Group

struct Profile: ParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Manage speaker profiles",
        subcommands: [ProfileList.self, ProfileSet.self]
    )
}

struct ProfileList: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "list",
        abstract: "List known speaker profiles"
    )

    @Option(name: .long, help: "Path to profiles JSON file")
    var profiles: String = "profiles.json"

    func run() throws {
        let loaded = try CLIProfile.load(from: profiles)
        if loaded.isEmpty {
            print("No profiles found in \(profiles)")
            return
        }
        print("\(loaded.count) profiles:")
        for p in loaded {
            print("  \(p.name) (\(p.embeddings.count) embeddings)")
        }
    }
}

struct ProfileSet: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "set",
        abstract: "Create or update a speaker profile from last run"
    )

    @Option(name: .long, help: "Path to profiles JSON file")
    var profiles: String = "profiles.json"

    @Option(name: .long, help: "Speaker label from last run (e.g. SPEAKER_00)")
    var speaker: String

    @Option(name: .long, help: "Name to assign to this speaker")
    var name: String

    func run() throws {
        // Load last run data
        let lastRunPath = NSTemporaryDirectory() + "diar_last_run.json"
        let lastRunURL = URL(fileURLWithPath: lastRunPath)
        guard FileManager.default.fileExists(atPath: lastRunPath) else {
            throw ValidationError("No last run data found. Run diarization first.")
        }
        let lastRunData = try Data(contentsOf: lastRunURL)
        let lastRun = try JSONDecoder().decode(LastRunData.self, from: lastRunData)

        guard let speakerData = lastRun.speakers.first(where: { $0.label == speaker }) else {
            let available = lastRun.speakers.map(\.label).joined(separator: ", ")
            throw ValidationError("Speaker '\(speaker)' not found in last run. Available: \(available)")
        }

        // Load or create profiles
        var loaded = (try? CLIProfile.load(from: profiles)) ?? []

        if let idx = loaded.firstIndex(where: { $0.name == name }) {
            // Add embedding to existing profile
            loaded[idx].embeddings.append(speakerData.embedding)
            print("Updated profile '\(name)' (\(loaded[idx].embeddings.count) embeddings)")
        } else {
            // Create new profile
            let profile = CLIProfile(name: name, embeddings: [speakerData.embedding])
            loaded.append(profile)
            print("Created profile '\(name)' with 1 embedding")
        }

        try CLIProfile.save(loaded, to: profiles)
    }
}

// MARK: - CLI Profile Type (test-target storage, not library code)

struct CLIProfile: Codable, SpeakerProfile {
    var name: String
    var embeddings: [[Float]]

    static func load(from path: String) throws -> [CLIProfile] {
        let url = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: path) else { return [] }
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode([CLIProfile].self, from: data)
    }

    static func save(_ profiles: [CLIProfile], to path: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .prettyPrinted
        let data = try encoder.encode(profiles)
        try data.write(to: URL(fileURLWithPath: path))
    }
}

struct LastRunSpeaker: Codable {
    let label: String
    let embedding: [Float]
}

struct LastRunData: Codable {
    let speakers: [LastRunSpeaker]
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
