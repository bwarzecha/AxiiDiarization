# AxiiDiarization

Native Swift speaker diarization using CoreML and Accelerate. Runs on macOS 14+ and iOS 17+ with zero external dependencies.

## Prerequisites

- macOS 14+ / iOS 17+
- Xcode (for building)
- Python 3 (for model conversion and evaluation)

## Python Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r eval/requirements.txt
```

## Build

```bash
# Library + CLI (from Tools/)
cd Tools && xcodebuild -scheme DiarCLI -derivedDataPath ../.build/xcode -destination 'platform=macOS' -configuration Release build

# Binary location
.build/xcode/Build/Products/Release/DiarCLI
```

**Use Release builds for evaluation and benchmarks.** Debug builds are 5-10x slower.

## Model Conversion (one-time)

### CoreML Models

```bash
# ResNet34 speaker embeddings -> CoreML (Apple Neural Engine)
.venv/bin/python3 eval/convert_resnet34_coreml.py

# Sortformer v2.1 segmentation -> CoreML
.venv/bin/python3 eval/convert_sortformer_coreml.py
```

This creates:
- `Models/wespeaker_resnet34.mlpackage` (ResNet34 speaker embeddings)
- `Models/sortformer_4spk_v21.mlpackage` (Sortformer v2.1 segmentation)

## Usage

```bash
CLI=.build/xcode/Build/Products/Release/DiarCLI

# Full diarization pipeline (default models, 10s window recommended)
$CLI run <audio.wav> --window-duration 10

# Custom model paths
$CLI run <audio.wav> --sortformer-model Models/sortformer_4spk_v21.mlpackage --emb-model Models/wespeaker_resnet34.mlpackage
```

Audio must be 16kHz mono 16-bit PCM WAV.

### Speaker Profiles

```bash
# Run with profile matching
$CLI run podcast.wav --profiles profiles.json

# Name a speaker from the last run
$CLI profile set --profiles profiles.json --speaker SPEAKER_00 --name "Alice"

# List known profiles
$CLI profile list --profiles profiles.json
```

Re-run on a different recording with the same `--profiles` file to auto-match speakers.

## Library API

### Batch Diarization

```swift
let pipeline = try DiarizationPipeline(
    sortformerModelPath: "Models/sortformer_4spk_v21.mlpackage",
    embModelPath: "Models/wespeaker_resnet34.mlpackage",
    windowDuration: 10.0
)
let result = pipeline.run(audio: samples)  // [Float] at 16kHz
for seg in result.segments {
    print("\(seg.speaker.label): \(seg.start)s - \(seg.end)s")
}
```

### Streaming (Incremental)

```swift
let session = pipeline.createSession()
session.addAudio(chunk1)
let partial = session.process()   // segments so far
session.addAudio(chunk2)
let updated = session.process()   // re-clustered with all data
let final = session.finalize()
```

### Speaker Matching

The library provides a protocol + pure functions. Apps define their own profile type:

```swift
struct MyProfile: SpeakerProfile, Codable {
    var name: String
    var embeddings: [[Float]]  // only requirement from protocol
}

let profiles: [MyProfile] = loadFromYourStorage()
let matches = SpeakerMatcher.match(speakers: result.speakers, against: profiles)
for match in matches {
    if let profile = match.profile {
        print("\(match.speaker.label) → \(profile.name) (confidence: \(match.confidence))")
    }
}

// Embedding utilities
let sim = SpeakerMatcher.cosineSimilarity(a, b)
let centroid = SpeakerMatcher.centroid(from: embeddings)
```

## Architecture

```
Sources/AxiiDiarization/
  Audio/FBank.swift              Kaldi-compatible mel filterbank (80 bins, Accelerate/vDSP)
  Audio/NeMoFBank.swift          NeMo-compatible mel filterbank for Sortformer (128 bins)
  Models/ResNet34CoreML.swift    ResNet34 CoreML wrapper (Apple Neural Engine)
  Models/SortformerSegmentation.swift  Sortformer v2.1 CoreML segmentation
  Pipeline/DiarizationPipeline.swift   Types, clustering, reconstruction
  Pipeline/DiarizationPipeline+Steps.swift  Segmentation + embedding extraction
  Pipeline/DiarizationSession.swift    Streaming session (incremental processing)
  Pipeline/Clustering.swift      AHC with centroid linkage
  Speaker/SpeakerMatcher.swift   SpeakerProfile protocol + matching + embedding math

Tools/Sources/DiarCLI/
  DiarCLI.swift                  CLI (run, profile)

Tools/Sources/DiarUI/
  DiarUIApp.swift                SwiftUI app with AppDelegate window activation
  AudioService.swift             Audio loading (any format) + AVAudioPlayer playback
  TimelineView.swift             Canvas-based segment visualization with playhead
  DiarUIViewModel.swift          Pipeline + streaming + FluidAudio transcription + sync
  ContentView.swift              Toolbar, timeline, transcript, speaker panel

Tests/AxiiDiarizationTests/
  ClusteringTests.swift          AHC clustering unit tests
  HelperTests.swift              Pipeline helper tests (activationsToSegments, maskAudio)
  SpeakerMatcherTests.swift      Matching + embedding math tests

eval/
  eval_swift.py                  DER benchmark against VoxConverse
  eval_embeddings.py             Within-recording embedding quality (EER)
  eval_cross_recording.py        Cross-recording speaker ID with AMI corpus
  convert_resnet34_coreml.py     ResNet34 -> CoreML conversion
  convert_sortformer_coreml.py   Sortformer -> CoreML conversion
  requirements.txt               Python dependencies
```

## Evaluation

Place 7 VoxConverse test files (`.wav` + `.rttm`) into `TestData/{simple,medium,hard}/`. These are gitignored due to size.

### DER Benchmark

```bash
# All 7 files with 10s window (recommended)
.venv/bin/python3 eval/eval_swift.py --window-duration 10

# Quick smoke test, specific files, save baseline
.venv/bin/python3 eval/eval_swift.py --category simple
.venv/bin/python3 eval/eval_swift.py --files akthc,ampme
.venv/bin/python3 eval/eval_swift.py --save-baseline
```

**Results (Sortformer v2.1, 10s window, CoreML):**

| File | Category | DER | Speakers (pred/gt) |
|------|----------|-----|-------------------|
| akthc | simple | 3.9% | 2/2 |
| ampme | simple | 2.6% | 3/3 |
| afjiv | medium | 7.6% | 5/5 |
| aisvi | medium | 3.0% | 8/8 |
| cjfer | hard | 10.8% | 19/15 |
| ldnro | hard | 4.0% | 17/15 |
| wewoz | hard | 5.2% | 13/12 |
| **Mean** | | **5.3%** | |

Window duration comparison:

| Window | Mean DER | Speaker count correct |
|--------|----------|-----------------------|
| 5s     | 6.4%     | 0/7                   |
| **10s**| **5.3%** | **4/7**               |
| 15s    | 5.8%     | 4/7                   |
| 30s    | 10.0%    | 4/7                   |

### Embedding Quality

```bash
# Within-recording speaker verification (EER)
python3 eval/eval_embeddings.py

# Cross-recording speaker identification (AMI corpus)
python3 eval/eval_cross_recording.py --max-groups 10
```

| Metric | Value | Notes |
|--------|-------|-------|
| Within-recording EER | 1.89% | 40 speakers, 400K+ pairs |
| Cross-recording identification | 94.8% | 41 speakers, 10 meeting groups, 480 tests |
| Mean profile stability | 0.71 | Cosine sim of same speaker across meetings |

The cross-recording evaluation uses the AMI Meeting Corpus Mix-Headset audio (all microphones mixed), representing a worst case for speaker separation. The script loads actual participant IDs from `meetings.xml` to handle label inconsistencies across meetings.

## Tests

```bash
xcodebuild test -scheme AxiiDiarization -derivedDataPath .build/xcode -destination 'platform=macOS'
```

40 tests covering clustering, pipeline helpers (activationsToSegments, maskAudio), and speaker matching (protocol, greedy assignment, embedding math). No model files required.

## DiarUI Validation App

SwiftUI app for validating diarization quality. Loads any audio format (MP3/M4A/WAV), visualizes speaker segments on a timeline, plays audio with synchronized transcript scrolling, and transcribes using FluidAudio (Parakeet TDT v3).

```bash
# Build (use Release for performance)
cd Tools && xcodebuild -scheme DiarUI -derivedDataPath ../.build/xcode -destination 'platform=macOS' -configuration Release build
.build/xcode/Build/Products/Release/DiarUI
```

Features:
- Load MP3/M4A/WAV/AIFF via AVFoundation
- Streaming diarization with progressive timeline updates
- Per-segment transcription with Parakeet TDT v3
- Synchronized playhead: timeline, transcript, and speaker panel all track current position
- Click transcript line or timeline to seek; drag slider to scrub
- Rename speakers and save profiles for cross-file matching

First run downloads the Parakeet model (~600MB). Profiles are saved to `~/Library/Application Support/DiarUI/profiles.json`.
