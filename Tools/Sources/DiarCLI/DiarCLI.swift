// CLI entry point for diarization pipeline.
// Commands: run, profile

import ArgumentParser
import AxiiDiarization
import Foundation

@main
struct DiarCLI: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "diar-cli",
        abstract: "Speaker diarization CLI (CoreML)",
        subcommands: [Run.self, Profile.self]
    )
}

// MARK: - Run Command

struct Run: ParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Run full diarization pipeline"
    )

    @Argument(help: "Path to WAV audio file (16kHz mono)")
    var audioPath: String

    @Option(name: .long, help: "Path to Sortformer CoreML model (.mlpackage)")
    var sortformerModel: String = "Models/sortformer_4spk_v21.mlpackage"

    @Option(name: .long, help: "Path to ResNet34 CoreML model (.mlpackage)")
    var embModel: String = "Models/wespeaker_resnet34.mlpackage"

    @Option(name: .long, help: "Sliding window duration in seconds (default: 30)")
    var windowDuration: Double = 30.0

    @Option(name: .long, help: "Path to speaker profiles JSON file for matching")
    var profiles: String?

    @Option(name: .long, help: "Min speaker activity ratio to extract embedding (default: 0.05)")
    var minActiveRatio: Double = 0.05

    @Option(name: .long, help: "Clustering cosine distance threshold (default: 0.5)")
    var clusteringThreshold: Double = 0.5

    @Option(name: .long, help: "Min embedding audio padding in seconds (default: 0.5)")
    var minEmbPadding: Double = 0.5

    @Option(name: .long, help: "Min embeddings per cluster; smaller clusters get absorbed (default: 1)")
    var minClusterSize: Int = 1

    @Flag(name: .long, help: "Print detailed debug info for each pipeline stage")
    var verbose: Bool = false

    func run() throws {
        let audio = try loadAudio(path: audioPath)
        let duration = Double(audio.count) / 16000.0
        print("Loaded audio: \(audio.count) samples (\(String(format: "%.1f", duration))s)")
        print("Using Sortformer + CoreML (window=\(String(format: "%.0f", windowDuration))s)")

        let pipeline = try DiarizationPipeline(
            sortformerModelPath: sortformerModel,
            embModelPath: embModel,
            windowDuration: windowDuration,
            clusteringThreshold: Float(clusteringThreshold),
            minActiveRatio: Float(minActiveRatio),
            minEmbPadding: minEmbPadding,
            minClusterSize: minClusterSize
        )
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
        var matchedNames = [String: String]()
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

        var loaded = (try? CLIProfile.load(from: profiles)) ?? []

        if let idx = loaded.firstIndex(where: { $0.name == name }) {
            loaded[idx].embeddings.append(speakerData.embedding)
            print("Updated profile '\(name)' (\(loaded[idx].embeddings.count) embeddings)")
        } else {
            let profile = CLIProfile(id: name, name: name, embeddings: [speakerData.embedding])
            loaded.append(profile)
            print("Created profile '\(name)' with 1 embedding")
        }

        try CLIProfile.save(loaded, to: profiles)
    }
}

// MARK: - CLI Profile Type

struct CLIProfile: Codable, SpeakerProfile {
    var id: String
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

    func readUInt32(_ d: Data, _ offset: Int) -> UInt32 {
        UInt32(d[offset]) | UInt32(d[offset+1]) << 8
            | UInt32(d[offset+2]) << 16 | UInt32(d[offset+3]) << 24
    }
    func readInt16(_ d: Data, _ offset: Int) -> Int16 {
        Int16(bitPattern: UInt16(d[offset]) | UInt16(d[offset+1]) << 8)
    }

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
