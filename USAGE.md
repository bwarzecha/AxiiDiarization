# AxiiDiarization Usage Guide

Step-by-step integration guide for the AxiiDiarization library. Uses [DiarUI](Tools/Sources/DiarUI/) as the reference implementation.

## Prerequisites

Before writing code, convert the CoreML models (one-time setup):

```bash
# Install NeMo environment
python3 -m venv .venv_nemo
.venv_nemo/bin/pip install nemo_toolkit[asr] coremltools

# Convert models
.venv_nemo/bin/python3 eval/convert_sortformer_coreml.py --batch-size 4 --mel-frames 1024
.venv_nemo/bin/python3 eval/convert_resnet34_coreml.py
```

This creates `Models/sortformer_4spk_v21.mlpackage` and `Models/wespeaker_resnet34.mlpackage`.

## Step 1: Initialize the Pipeline

Create a `DiarizationPipeline` with paths to both CoreML models and a window duration.

```swift
import AxiiDiarization

let pipeline = try DiarizationPipeline(
    sortformerModelPath: "Models/sortformer_4spk_v21.mlpackage",
    embModelPath: "Models/wespeaker_resnet34.mlpackage",
    windowDuration: 10.0  // 10s recommended for best accuracy
)
```

**Window duration** controls the sliding window size for segmentation. 10s gives the best balance of accuracy (5.3% DER) and speaker count estimation. See the README results table for comparisons.

Model loading compiles the CoreML models on first use (~2-5s). Subsequent launches use the cached compiled model.

## Step 2: Prepare Audio

Audio must be **16kHz mono Float32** samples. If your source is a file (WAV, MP3, M4A), convert it first.

```swift
import AVFoundation

func loadAudio(url: URL) throws -> [Float] {
    let file = try AVAudioFile(forReading: url)
    let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!

    guard let buffer = AVAudioPCMBuffer(
        pcmFormat: format,
        frameCapacity: AVAudioFrameCount(file.length)
    ) else { throw AudioError.bufferCreation }

    let converter = AVAudioConverter(from: file.processingFormat, to: format)!
    try converter.convert(to: buffer, from: file)

    let ptr = buffer.floatChannelData![0]
    return Array(UnsafeBufferPointer(start: ptr, count: Int(buffer.frameLength)))
}
```

DiarUI's [AudioService](Tools/Sources/DiarUI/AudioService.swift) shows a complete implementation with playback support.

## Step 3a: Batch Processing

For offline/complete audio, use `pipeline.run()`:

```swift
let samples: [Float] = try loadAudio(url: audioURL)
let result = pipeline.run(audio: samples)

// Print segments
for segment in result.segments {
    let start = String(format: "%.2f", segment.start)
    let end = String(format: "%.2f", segment.end)
    print("\(segment.speaker.label): \(start)s - \(end)s")
}

// Print detected speakers
print("\(result.speakers.count) speakers detected")
```

**Output types:**

- `DiarizationResult.segments` — array of `DiarizationSegment`, sorted chronologically. Each segment has `.start`, `.end` (seconds), `.speaker`, and `.identification` (`.unknown`, `.autoMatched`, or `.pinned`).
- `DiarizationResult.speakers` — array of unique `Speaker` objects. Each has `.label` ("SPEAKER_00", "SPEAKER_01", ...) and `.embedding` (256-dim float vector).
- `DiarizationResult.enrichedEmbeddings(for:)` — returns enriched embeddings for a registered speaker profile (see Step 5).

Processing speed is ~400x real-time on Apple Silicon (a 10-minute file processes in ~1.5s).

## Step 3b: Streaming Processing

For real-time or incremental audio, use a `DiarizationSession`:

```swift
// 1. Create a session from the pipeline
let session = pipeline.createSession()

// 2. Feed audio in chunks (any size)
let chunkDuration = 15.0  // seconds per feed
let chunkSamples = Int(chunkDuration * 16000.0)

var offset = 0
while offset < samples.count {
    let end = min(offset + chunkSamples, samples.count)
    let chunk = Array(samples[offset..<end])
    offset = end

    // 3. Add audio and process
    session.addAudio(chunk)
    let result = session.process()

    // 4. Use partial results (segments may change as more audio arrives)
    print("After \(Double(offset) / 16000.0)s: \(result.segments.count) segments, \(result.speakers.count) speakers")
}

// 5. Finalize when done
let finalResult = session.finalize()
```

**How streaming works:**

- `addAudio()` appends samples to an internal buffer.
- `process()` segments only *new* windows (avoids re-processing), extracts embeddings for new chunks, then **re-clusters all embeddings globally**. This means speaker labels stabilize as more audio arrives.
- `finalize()` processes any remaining complete windows and returns the final result.
- Feed chunks of any size — the session internally tracks which windows have been processed.

DiarUI feeds 15s chunks with a 50ms timer between feeds to keep the UI responsive. See [DiarUIViewModel.swift:192-260](Tools/Sources/DiarUI/DiarUIViewModel.swift#L192-L260).

## Step 4: Working with Results

### Segments

Each `DiarizationSegment` represents a contiguous speech region by one speaker:

```swift
for segment in result.segments {
    segment.start           // Double — start time in seconds
    segment.end             // Double — end time in seconds
    segment.speaker         // Speaker — raw cluster info (label + embedding)
    segment.identification  // SpeakerIdentification — .unknown, .autoMatched, or .pinned
}
```

Segments are sorted by start time. Overlapping speech (multiple speakers talking simultaneously) produces separate overlapping segments.

### Speakers

Each `Speaker` has a label and a 256-dimensional voice embedding:

```swift
for speaker in result.speakers {
    speaker.label      // String — "SPEAKER_00", "SPEAKER_01", ...
    speaker.embedding  // [Float] — 256-dim L2-normalized centroid
}
```

Labels are assigned in order of first appearance. Embeddings can be stored for cross-recording speaker identification (see Step 5).

### Grouping Consecutive Segments

For transcript-style output, group consecutive same-speaker segments:

```swift
func groupConsecutive(_ segments: [DiarizationSegment]) -> [[DiarizationSegment]] {
    guard !segments.isEmpty else { return [] }
    var groups = [[DiarizationSegment]]()
    var current = [segments[0]]
    for seg in segments.dropFirst() {
        if seg.speaker.label == current.last!.speaker.label {
            current.append(seg)
        } else {
            groups.append(current)
            current = [seg]
        }
    }
    groups.append(current)
    return groups
}

// Usage: each group is one speaker turn
for group in groupConsecutive(result.segments) {
    let speaker = group.first!.speaker.label
    let start = group.first!.start
    let end = group.last!.end
    print("[\(speaker)] \(start)s - \(end)s")
}
```

## Step 5: Speaker Identity Tracking

The library tracks speaker identity across streaming `process()` calls. Apps define a profile type conforming to `SpeakerProfile` — the protocol requires `id` (a stable string identifier) and `embeddings`:

### Define a Profile Type

```swift
struct MyProfile: SpeakerProfile, Codable, Sendable {
    var id: String              // stable identifier (UUID string, database ID, etc.)
    var name: String            // app-owned — not part of the protocol
    var embeddings: [[Float]]   // voice embeddings for matching
}
```

The library only uses `id` and `embeddings`. Display name, metadata, and storage are app concerns.

### Pre-load Known Speakers

Pass saved profiles when creating a session. The library auto-matches speakers against them:

```swift
let saved: [MyProfile] = loadProfiles()
let session = pipeline.createSession(knownSpeakers: saved)

session.addAudio(chunk)
let result = session.process()
```

### Read Identification on Segments

Every segment carries a `SpeakerIdentification` enum:

```swift
for seg in result.segments {
    switch seg.identification {
    case .unknown:
        // Clustering only — no registered speaker matched
        print("\(seg.speaker.label): \(seg.start)s - \(seg.end)s")
    case .autoMatched(let speakerID, let confidence):
        // Cluster centroid matched a registered speaker
        let name = saved.first { $0.id == speakerID }?.name ?? speakerID
        print("\(name) (\(Int(confidence * 100))%): \(seg.start)s - \(seg.end)s")
    case .pinned(let speakerID):
        // User confirmed — pinned by time range, survives re-clustering
        let name = saved.first { $0.id == speakerID }?.name ?? speakerID
        print("\(name) [pinned]: \(seg.start)s - \(seg.end)s")
    }
}
```

### Pin Segments to a Speaker

When a user identifies a speaker, snapshot the time ranges and pin them. The library captures chunk embeddings from overlapping time ranges into the speaker's profile:

```swift
// Snapshot time ranges at edit-start (labels may shuffle later — time ranges don't)
let snapshot = result.segments
    .filter { $0.speaker.label == "SPEAKER_02" }
    .map { ($0.start, $0.end) }

// Pin to a profile — auto-registers if not already known
let charlie = MyProfile(id: UUID().uuidString, name: "Charlie", embeddings: [])
session.pinSegments(snapshot, toSpeaker: charlie)

// Next process() call: pinned segments stay pinned, other segments may auto-match
let updated = session.process()
```

Pinned segments are sacred — they survive re-clustering. The captured embeddings also enable auto-matching for future `process()` calls.

### Correct a Wrong Match

If a segment is wrongly auto-detected, pin it to the right speaker:

```swift
session.pinSegments([(8.0, 8.20)], toSpeaker: charlieProfile)
// Captures embedding → improves Charlie's profile for future matching
```

### Unpin Segments

To revert pinned segments back to auto-detection:

```swift
session.unpinSegments([(8.0, 8.20)])
```

### Export Enriched Embeddings

After a session, export enriched embeddings (original + captured from pins) back to your profiles:

```swift
let final = session.finalize()
for i in 0..<profiles.count {
    if let embs = final.enrichedEmbeddings(for: profiles[i]) {
        profiles[i].embeddings = embs
    }
}
saveProfiles(profiles, to: "profiles.json")
```

Each session enriches profiles with new embeddings from pinned segments. More embeddings = better matching in future sessions.

### Standalone Matching (Batch Mode)

For batch (non-streaming) diarization, match speakers directly with `SpeakerMatcher`:

```swift
let matches = SpeakerMatcher.match(
    speakers: result.speakers,
    against: profiles,
    threshold: 0.25  // minimum cosine similarity (default)
)

for match in matches {
    if let profile = match.profile {
        print("\(match.speaker.label) → \(profile.name) (confidence: \(match.confidence))")
    } else {
        print("\(match.speaker.label) → unknown speaker")
    }
}
```

`match()` uses greedy assignment — each profile matches at most one speaker. Results are sorted by confidence (highest first).

### Embedding Utilities

```swift
// Cosine similarity between two embeddings (-1 to 1)
let sim = SpeakerMatcher.cosineSimilarity(embA, embB)

// L2-normalize an embedding
let normalized = SpeakerMatcher.l2Normalize(embedding)

// Compute centroid from multiple embeddings
let centroid = SpeakerMatcher.centroid(from: embeddings)
```

## Step 6: Persist Profiles

Profiles are plain `Codable` structs — store them however fits your app:

```swift
// Save
func saveProfiles(_ profiles: [MyProfile], to path: String) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = .prettyPrinted
    if let data = try? encoder.encode(profiles) {
        try? data.write(to: URL(fileURLWithPath: path))
    }
}

// Load
func loadProfiles(from path: String) -> [MyProfile] {
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
          let profiles = try? JSONDecoder().decode([MyProfile].self, from: data)
    else { return [] }
    return profiles
}
```

DiarUI stores profiles at `~/Library/Application Support/DiarUI/profiles.json`. The CLI uses a user-specified `--profiles` path.

## Complete Example: Batch + Profiles

```swift
import AxiiDiarization

// 1. Load pipeline
let pipeline = try DiarizationPipeline(
    sortformerModelPath: "Models/sortformer_4spk_v21.mlpackage",
    embModelPath: "Models/wespeaker_resnet34.mlpackage",
    windowDuration: 10.0
)

// 2. Load audio (16kHz mono float32)
let samples: [Float] = try loadAudio(url: URL(fileURLWithPath: "recording.wav"))

// 3. Run diarization
let result = pipeline.run(audio: samples)

// 4. Match against known profiles
var profiles: [MyProfile] = loadProfiles(from: "profiles.json")
let matches = SpeakerMatcher.match(speakers: result.speakers, against: profiles)

// 5. Print results with names
let nameMap = Dictionary(uniqueKeysWithValues:
    matches.compactMap { m in m.profile.map { (m.speaker.label, $0.name) } }
)

for segment in result.segments {
    let name = nameMap[segment.speaker.label] ?? segment.speaker.label
    print(String(format: "%@ %.2fs - %.2fs", name, segment.start, segment.end))
}

// 6. Save new speaker embedding to profile
if let newSpeaker = result.speakers.first(where: { nameMap[$0.label] == nil }) {
    let newProfile = MyProfile(
        id: UUID().uuidString, name: "New Person",
        embeddings: [newSpeaker.embedding]
    )
    profiles.append(newProfile)
    saveProfiles(profiles, to: "profiles.json")
}
```

## Complete Example: Streaming + Identity Tracking

```swift
import AxiiDiarization

// 1. Load pipeline + saved profiles
let pipeline = try DiarizationPipeline(
    sortformerModelPath: "Models/sortformer_4spk_v21.mlpackage",
    embModelPath: "Models/wespeaker_resnet34.mlpackage",
    windowDuration: 10.0
)
var profiles: [MyProfile] = loadProfiles(from: "profiles.json")

// 2. Create session with known speakers
let session = pipeline.createSession(knownSpeakers: profiles)

// 3. Feed audio in chunks
let samples: [Float] = try loadAudio(url: URL(fileURLWithPath: "meeting.wav"))
let chunkSize = Int(15.0 * 16000.0)
var offset = 0

while offset < samples.count {
    let end = min(offset + chunkSize, samples.count)
    session.addAudio(Array(samples[offset..<end]))
    offset = end

    let result = (offset >= samples.count)
        ? session.finalize()    // last chunk
        : session.process()     // intermediate

    // 4. Display with identity info
    for seg in result.segments {
        switch seg.identification {
        case .unknown:
            print("\(seg.speaker.label): \(seg.start)s - \(seg.end)s")
        case .autoMatched(let id, let conf):
            let name = profiles.first { $0.id == id }?.name ?? id
            print("\(name) (\(Int(conf * 100))%): \(seg.start)s - \(seg.end)s")
        case .pinned(let id):
            let name = profiles.first { $0.id == id }?.name ?? id
            print("\(name) [pinned]: \(seg.start)s - \(seg.end)s")
        }
    }
}

// 5. User identifies a speaker mid-session
let snapshot = session.process().segments
    .filter { $0.speaker.label == "SPEAKER_01" }
    .map { ($0.start, $0.end) }
let alice = MyProfile(id: UUID().uuidString, name: "Alice", embeddings: [])
session.pinSegments(snapshot, toSpeaker: alice)
profiles.append(alice)

// 6. Export enriched embeddings
let final = session.finalize()
for i in 0..<profiles.count {
    if let embs = final.enrichedEmbeddings(for: profiles[i]) {
        profiles[i].embeddings = embs
    }
}
saveProfiles(profiles, to: "profiles.json")
```

## Tips

- **Use Release builds** for any real workload. Debug builds are 5-10x slower.
- **10s windows** give the best DER. Use 15s if you need to cover more speakers per window.
- **Verbose mode**: set `pipeline.verbose = true` for detailed debug output (chunk activations, cluster counts, timing).
- **Thread safety**: `DiarizationPipeline` and `DiarizationSession` are safe to call from background threads. Run heavy processing off the main thread in UI apps.
- **Audio format**: always 16kHz mono. Higher sample rates or stereo will produce incorrect results.
