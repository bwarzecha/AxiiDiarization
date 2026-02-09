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

## Weight Conversion (one-time)

Convert PyTorch `.npz` weights to `.safetensors` for mlx-swift:

```bash
.venv/bin/python3 eval/convert_weights.py
```

This creates:
- `Models/wespeaker_resnet34.safetensors` (ResNet34 speaker embeddings)
- `Models/segmentation_pyannet.safetensors` (PyanNet segmentation)

Source weights are read from `/Users/bartosz/dev/diarization-model/poc/003_mlx_embeddings/reference_data/`.

## Usage

```bash
CLI=.build/xcode/Build/Products/Release/DiarCLI

# Extract 256-dim speaker embedding
$CLI embed <audio.wav> --weights Models/wespeaker_resnet34.safetensors

# Run segmentation model (per-frame speaker activity)
$CLI segment <audio.wav> --weights Models/segmentation_pyannet.safetensors

# Full diarization pipeline
$CLI run <audio.wav> --seg-weights Models/segmentation_pyannet.safetensors --emb-weights Models/wespeaker_resnet34.safetensors
```

Audio must be 16kHz mono 16-bit PCM WAV.

## Architecture

```
Sources/AxiiDiarization/
  Audio/FBank.swift              Kaldi-compatible mel filterbank (80 bins)
  Models/WeSpeakerResNet.swift   ResNet34 + TSTP pooling -> 256-dim embeddings
  Models/SincNet.swift           Learnable sinc filterbank frontend
  Models/PyanNet.swift           BiLSTM x4 -> 7-class segmentation
  Pipeline/DiarizationPipeline.swift  Full pipeline orchestration
  Pipeline/Clustering.swift      AHC with centroid linkage
  Utils/WeightLoader.swift       Safetensors loading
  Utils/PowersetMapping.swift    7-class powerset -> per-speaker probs

Sources/DiarCLI/
  DiarCLI.swift                  CLI entry point (embed, segment, run)

eval/
  eval_swift.py                  DER benchmark against VoxConverse
  convert_weights.py             PyTorch .npz -> .safetensors conversion
  requirements.txt               Python dependencies
```

## Evaluation

Place 7 VoxConverse test files (`.wav` + `.rttm`) into `TestData/{simple,medium,hard}/`. These are gitignored due to size.

Run the DER benchmark:

```bash
# Run all 7 files (~8 min with Release build)
.venv/bin/python3 eval/eval_swift.py

# Quick smoke test — simple category only (~40s)
.venv/bin/python3 eval/eval_swift.py --category simple

# By category
.venv/bin/python3 eval/eval_swift.py --category medium
.venv/bin/python3 eval/eval_swift.py --category hard

# Specific file(s) only
.venv/bin/python3 eval/eval_swift.py --files akthc,ampme

# Save current results as baseline for future comparison
.venv/bin/python3 eval/eval_swift.py --save-baseline
```

When a baseline exists, the output shows per-file DER deltas so you can see the impact of changes.

**Results (Swift Release vs Python baseline):**

| File | Category | Python DER | Swift DER | Speakers (pred/gt) |
|------|----------|-----------|-----------|-------------------|
| akthc | simple | 7.9% | 7.3% | 2/2 |
| ampme | simple | 7.4% | 7.3% | 4/3 |
| afjiv | medium | 17.4% | 18.7% | 7/5 |
| aisvi | medium | 6.2% | 6.3% | 9/8 |
| cjfer | hard | 12.8% | 13.0% | 21/15 |
| ldnro | hard | 7.2% | 6.7% | 18/15 |
| wewoz | hard | 9.4% | 11.2% | 12/12 |
| **Mean** | | **9.8%** | **10.1%** | |

## Validation (per-component)

Test with VoxConverse `akthc.wav` (2 speakers, 1.9 min):

- **Phase 1**: `embed` -> cosine similarity > 0.999 vs Python embedding
- **Phase 2**: `segment` -> frame probabilities match Python (< 1e-4 diff)
- **Phase 3**: `run` -> DER within 2% of Python pipeline (target < 11.8%)
