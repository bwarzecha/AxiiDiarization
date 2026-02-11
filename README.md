# AxiiDiarization

Native Swift speaker diarization using mlx-swift. Ported from the MLX Python pipeline (POC 003/004) which achieved 9.8% DER / 91.5% speaker ID accuracy.

## Prerequisites

- macOS 14+
- Xcode (required for Metal shader compilation)
- Python 3 (for weight conversion and evaluation)

## Python Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r eval/requirements.txt
```

## Build

**IMPORTANT:** Must use `xcodebuild`, not `swift build`. The MLX Metal shaders require Xcode's Metal compiler toolchain to produce the `.metallib` bundle.

```bash
# Debug build
xcodebuild -scheme DiarCLI -derivedDataPath .build/xcode -destination 'platform=macOS' build

# Release build (REQUIRED for evaluation and production use)
xcodebuild -scheme DiarCLI -derivedDataPath .build/xcode -destination 'platform=macOS' -configuration Release build

# Binary locations
.build/xcode/Build/Products/Debug/DiarCLI     # Debug (slow, may fail on large files)
.build/xcode/Build/Products/Release/DiarCLI   # Release (use this for eval/benchmarks)
```

**NEVER run evaluation or benchmarks with the Debug binary.** Debug builds are 5-10x slower and the clustering algorithm may fail on files with many speakers (15+) due to unoptimized O(n³) loops. Always use the Release binary for evaluation and any performance-sensitive work.

`swift build` will compile but the binary will crash at runtime with "Failed to load the default metallib".

## Model Conversion (one-time)

### MLX Weights

Convert PyTorch `.npz` weights to `.safetensors` for mlx-swift:

```bash
.venv/bin/python3 eval/convert_weights.py
```

This creates:
- `Models/wespeaker_resnet34.safetensors` (ResNet34 speaker embeddings, MLX backend)
- `Models/segmentation_pyannet.safetensors` (PyanNet segmentation)

Source weights are read from `/Users/bartosz/dev/diarization-model/poc/003_mlx_embeddings/reference_data/`.

### CoreML Models

Convert ResNet34 embeddings to CoreML for Apple Neural Engine:

```bash
.venv/bin/python3 eval/convert_resnet34_coreml.py
```

This creates `Models/wespeaker_resnet34.mlpackage`. The conversion verifies numerical equivalence (cosine sim > 0.999 vs PyTorch).

## Usage

```bash
CLI=.build/xcode/Build/Products/Release/DiarCLI

# Extract 256-dim speaker embedding (MLX backend)
$CLI embed <audio.wav> --weights Models/wespeaker_resnet34.safetensors

# Extract embedding with CoreML (Apple Neural Engine)
$CLI embed <audio.wav> --emb-model Models/wespeaker_resnet34.mlpackage

# Extract raw embedding as space-separated floats (for scripting)
$CLI embed <audio.wav> --raw

# Run segmentation model (per-frame speaker activity)
$CLI segment <audio.wav> --weights Models/segmentation_pyannet.safetensors

# Full diarization pipeline (PyanNet segmentation + MLX embeddings)
$CLI run <audio.wav> --seg-weights Models/segmentation_pyannet.safetensors --emb-weights Models/wespeaker_resnet34.safetensors

# Sortformer pipeline with CoreML embeddings (recommended)
$CLI run <audio.wav> --sortformer-model Models/sortformer_4spk_v21.mlpackage --emb-model Models/wespeaker_resnet34.mlpackage

# Sortformer with custom window duration (default: 30s)
$CLI run <audio.wav> --sortformer-model Models/sortformer_4spk_v21.mlpackage --window-duration 15
```

Audio must be 16kHz mono 16-bit PCM WAV.

### Speaker Profiles

```bash
# Run with profile matching
$CLI run podcast.wav --sortformer-model Models/sortformer_4spk_v21.mlpackage \
  --emb-model Models/wespeaker_resnet34.mlpackage --profiles profiles.json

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
    embModelPath: "Models/wespeaker_resnet34.mlpackage"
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
  Audio/FBank.swift              Kaldi-compatible mel filterbank (80 bins)
  Audio/NeMoFBank.swift          NeMo-compatible mel filterbank for Sortformer
  Models/WeSpeakerResNet.swift   ResNet34 + TSTP pooling -> 256-dim embeddings (MLX)
  Models/ResNet34CoreML.swift    ResNet34 CoreML wrapper (Apple Neural Engine)
  Models/SortformerSegmentation.swift  Sortformer CoreML segmentation
  Models/SincNet.swift           Learnable sinc filterbank frontend
  Models/PyanNet.swift           BiLSTM x4 -> 7-class segmentation
  Pipeline/DiarizationPipeline.swift   Types, clustering, reconstruction
  Pipeline/DiarizationPipeline+Steps.swift  Segmentation + embedding extraction
  Pipeline/DiarizationSession.swift    Streaming session (incremental processing)
  Pipeline/Clustering.swift      AHC with centroid linkage
  Speaker/SpeakerMatcher.swift   SpeakerProfile protocol + matching + embedding math
  Utils/WeightLoader.swift       Safetensors loading
  Utils/PowersetMapping.swift    7-class powerset -> per-speaker probs

Sources/DiarCLI/
  DiarCLI.swift                  CLI (embed, segment, run, profile)

Sources/DiarUI/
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
  convert_weights.py             PyTorch .npz -> .safetensors conversion
  convert_resnet34_coreml.py     ResNet34 -> CoreML conversion
  convert_sortformer_coreml.py   Sortformer -> CoreML conversion
  requirements.txt               Python dependencies
```

## Evaluation

Place 7 VoxConverse test files (`.wav` + `.rttm`) into `TestData/{simple,medium,hard}/`. These are gitignored due to size.

### DER Benchmark

```bash
# PyanNet backend (all 7 files, ~8 min)
.venv/bin/python3 eval/eval_swift.py

# Sortformer backend with CoreML embeddings
.venv/bin/python3 eval/eval_swift.py --pipeline sortformer --emb-model Models/wespeaker_resnet34.mlpackage

# Sortformer with 15s window (recommended)
.venv/bin/python3 eval/eval_swift.py --pipeline sortformer --emb-model Models/wespeaker_resnet34.mlpackage --window-duration 15

# Quick smoke test, specific files, save baseline
.venv/bin/python3 eval/eval_swift.py --category simple
.venv/bin/python3 eval/eval_swift.py --files akthc,ampme
.venv/bin/python3 eval/eval_swift.py --save-baseline
```

**Results (Sortformer 15s window, CoreML embeddings):**

| File | Category | DER | Speakers (pred/gt) |
|------|----------|-----|-------------------|
| akthc | simple | 5.7% | 3/2 |
| ampme | simple | 4.5% | 3/3 |
| afjiv | medium | 9.2% | 6/5 |
| aisvi | medium | 4.2% | 8/8 |
| cjfer | hard | 10.7% | 15/15 |
| ldnro | hard | 5.2% | 15/15 |
| wewoz | hard | 5.0% | 12/12 |
| **Mean** | | **6.4%** | |

Previous baselines: PyanNet Swift 10.1%, Python 9.8%.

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
xcodebuild test -scheme AxiiDiarization-Package -derivedDataPath .build/xcode -destination 'platform=macOS'
```

40 tests covering clustering, pipeline helpers (activationsToSegments, maskAudio), and speaker matching (protocol, greedy assignment, embedding math). No model files required.

## DiarUI Validation App

SwiftUI app for validating diarization quality. Loads any audio format (MP3/M4A/WAV), visualizes speaker segments on a timeline, plays audio with synchronized transcript scrolling, and transcribes using FluidAudio (Parakeet TDT v3).

```bash
# Build (use Release for performance)
xcodebuild -scheme DiarUI -derivedDataPath .build/xcode -destination 'platform=macOS' -configuration Release build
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
