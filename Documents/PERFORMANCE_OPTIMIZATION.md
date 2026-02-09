# AxiiDiarization Performance Optimization

## Problem Statement

The Swift/MLX diarization pipeline runs at approximately **5x real-time** (a 10-second audio clip takes ~50 seconds to process). The target is **<1x real-time**. Profiling observation: the pipeline is **CPU-heavy and GPU-underutilized**.

This document captures the full root-cause analysis, research findings, and specific code changes required to optimize performance.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Root Cause Analysis: Why CPU-Heavy?](#2-root-cause-analysis-why-cpu-heavy)
3. [Research: MLX Performance Patterns](#3-research-mlx-performance-patterns)
4. [Research: CoreML vs MLX](#4-research-coreml-vs-mlx)
5. [Optimization Plan](#5-optimization-plan)
6. [Detailed Code Changes](#6-detailed-code-changes)
7. [References](#7-references)

---

## 1. Architecture Overview

### Data Flow

```
Audio (16kHz mono)
  |
  v
Phase 1: SEGMENTATION (PyanNet per 10s chunk)
  SincNet (learnable sinc filters + Conv1d)
    -> BiLSTM x4 layers (60 -> 256)
    -> Linear (256 -> 128 -> 7)
    -> PowersetMapping (7 classes -> 3 speakers)
  |
  v
Phase 2: SPEAKER COUNT ESTIMATION
  Overlap-add voting across chunks
  |
  v
Phase 3: EMBEDDING EXTRACTION (ResNet34 per speaker per chunk)
  FBank (80 mel bins)
    -> ResNet34 Conv2d layers
    -> TSTP pooling
    -> Linear (5120 -> 256)
  |
  v
Phase 4: CLUSTERING (AHC)
  Cosine distance, centroid linkage, threshold=0.5
  |
  v
Phase 5: RECONSTRUCTION
  Map local speakers -> global, aggregate, threshold
  -> [DiarizationSegment]
```

### File Map

| File | LOC | Role |
|------|-----|------|
| `Sources/AxiiDiarization/Pipeline/DiarizationPipeline.swift` | 428 | Full pipeline orchestration |
| `Sources/AxiiDiarization/Models/PyanNet.swift` | 86 | BiLSTM segmentation model |
| `Sources/AxiiDiarization/Models/SincNet.swift` | 177 | Learnable filterbank frontend |
| `Sources/AxiiDiarization/Models/WeSpeakerResNet.swift` | 127 | ResNet34 speaker embedding |
| `Sources/AxiiDiarization/Audio/FBank.swift` | 145 | Mel filterbank extraction |
| `Sources/AxiiDiarization/Pipeline/Clustering.swift` | 127 | Agglomerative clustering |
| `Sources/AxiiDiarization/Utils/PowersetMapping.swift` | 47 | 7-class to 3-speaker decode |

---

## 2. Root Cause Analysis: Why CPU-Heavy?

### Issue 1: Sequential Single-Chunk Processing with Sync Barriers (CRITICAL)

**Location:** `DiarizationPipeline.swift:118-160` (`segmentChunks`)

The segmentation loop processes chunks one-by-one with batch size=1. Each iteration creates two GPU sync barriers (`eval()` calls) and immediately converts results to CPU Swift arrays:

```swift
// Current code: DiarizationPipeline.swift lines 124-156
var offset = 0
while offset < audio.count {
    // 1. Build chunk on CPU
    var chunkAudio = [Float](repeating: 0, count: windowSamples)
    let end = min(offset + windowSamples, audio.count)
    for i in offset..<end { chunkAudio[i - offset] = audio[i] }

    // 2. Transfer to GPU, run model (batch=1)
    let waveform = MLXArray(chunkAudio).reshaped([1, 1, windowSamples])
    let logits = segModel(waveform)
    eval(logits)                          // <-- SYNC BARRIER #1

    // 3. More GPU work
    let speakerProbs = PowersetMapping.decode(logitsNp)
    let binarized = PowersetMapping.binarize(speakerProbs)
    eval(speakerProbs, binarized)         // <-- SYNC BARRIER #2

    // 4. Pull everything to CPU immediately
    let spFlat: [Float] = speakerProbs.reshaped([-1]).asArray(Float.self)
    let binFlat: [Float] = binarized.reshaped([-1]).asArray(Float.self)

    // 5. Store as pure Swift arrays
    for f in 0..<numFrames {
        for s in 0..<numLocalSpeakers {
            probsArr[f][s] = spFlat[f * numLocalSpeakers + s]
            binArr[f][s] = binFlat[f * numLocalSpeakers + s]
        }
    }
    offset += stepSamples
}
```

**Why this is slow:**
- For a 2-minute audio file with 10s windows and 10% step: **~12 chunks** = **24 sync barriers**
- Each `eval()` flushes the GPU command queue and blocks the CPU until GPU finishes
- Batch size=1 means 128x128 LSTM matmuls (tiny, GPU massively underutilized)
- The CPU loop between chunks prevents GPU pipelining
- The `for i in offset..<end` copy loop is O(160,000) CPU iterations per chunk

### Issue 2: Per-Speaker-Per-Chunk Embedding Extraction (CRITICAL)

**Location:** `DiarizationPipeline.swift:189-228` (`extractChunkEmbeddings`)

For each chunk, for each of 3 local speakers, the code:
1. Runs `maskAudio()` on CPU (Swift loop, line 376-387)
2. Converts to MLXArray
3. Runs FBank on GPU
4. Runs ResNet34 on GPU
5. Calls `eval(emb)` (sync barrier)
6. Converts embedding back to `[Float]` on CPU

```swift
// Current code: DiarizationPipeline.swift lines 199-224
for (c, chunk) in chunks.enumerated() {
    for s in 0..<numLocalSpeakers {
        let activity = chunk.binarized.map { $0[s] }       // CPU
        let meanActivity = activity.reduce(0, +) / ...      // CPU
        guard meanActivity >= minActiveRatio else { continue }

        var activeAudio = maskAudio(                         // CPU loop
            audio: chunkAudio, frameMask: activity, frameShift: frameShift
        )

        let fbank = FBank.computeCentered(MLXArray(activeAudio))  // GPU
        let emb = embModel(fbank)                                  // GPU
        eval(emb)                                                  // SYNC BARRIER

        let embArray: [Float] = emb[0].asArray(Float.self)        // GPU -> CPU
        embeddings[c][s] = embArray
    }
}
```

**Why this is slow:**
- 12 chunks x 2 active speakers = **~24 separate GPU dispatches** with sync barriers
- `maskAudio()` is a pure CPU loop that copies audio samples one frame at a time
- Each ResNet34 inference is batch=1
- GPU is idle during CPU masking and data conversion

### Issue 3: Mel Filterbank Matrix Recomputed Every Call

**Location:** `FBank.swift:20-77` (`compute`)

The `kaldiMelFilterbank()` function builds an `(80, 256)` matrix from scratch every time `compute()` is called. This involves:
- CPU loops to compute mel points and bin indices (lines 102-112)
- CPU nested loops to build triangular filters (lines 117-132)
- Swift `[Float]` array flattening and MLXArray conversion (line 134)

```swift
// Current code: FBank.swift lines 40-44
// This runs EVERY call to FBank.compute():
let melFilters = kaldiMelFilterbank(
    numMelBins: numMelBins, fftSize: fftSize,
    sampleRate: sampleRate, lowFreq: lowFreq, highFreq: nyquist
)
```

The mel filter matrix is a **constant** that depends only on fixed parameters (sample rate, mel bins, FFT size). It should be computed once.

### Issue 4: Sinc Filters Recomputed Every Forward Pass

**Location:** `SincNet.swift:59-102` (`ParamSincFB.callAsFunction`)

Every forward pass through the segmentation model recomputes all 80 sinc bandpass filters from the `lowHz` and `bandHz` parameters. After weight loading, these parameters are frozen (inference only). The computation involves:

```swift
// Current code: SincNet.swift lines 60-101
// This runs EVERY forward pass:
let low = minLowHz + abs(lowHz)
let high = clip(low + minBandHz + abs(bandHz), ...)
let band = squeezed(high - low, axis: 1)
let ftLow = matmul(low, nBuffer)      // GPU matmul
let ftHigh = matmul(high, nBuffer)    // GPU matmul
let bpLeft = ((sin(ftHigh) - sin(ftLow)) / (nBuffer / 2)) * windowBuffer
// ... 20+ more operations to build filters
var filters = concatenated([bandPassCos, bandPassSin], axis: 0)
filters = expandedDimensions(filters, axis: -1)
// Then used in conv1d
let out = conv1d(x, filters, stride: convStride)
```

That's ~25 MLX operations to produce a constant `(80, 251, 1)` tensor every single forward pass.

### Issue 5: Excessive Transposing in SincNet (~12 per forward pass)

**Location:** `SincNet.swift:127-163` (`SincNet.callAsFunction`)

The code transposes data back and forth between `(B, C, T)` and `(B, T, C)` for every operation:

```swift
// Current code: SincNet.swift lines 127-163
// Each block does 2 transposes (sometimes 4):
var x = transposed(waveform, axes: [0, 2, 1])   // transpose #1
x = wav_norm(x)
x = transposed(x, axes: [0, 2, 1])              // transpose #2

x = sincfb(x)
x = abs(x)
x = SincNet.maxPool1d(x, kernel: 3)
x = transposed(x, axes: [0, 2, 1])              // transpose #3
x = norm0(x)
x = transposed(x, axes: [0, 2, 1])              // transpose #4
x = leakyRelu(x)

x = transposed(x, axes: [0, 2, 1])              // transpose #5
x = conv1(x)
x = transposed(x, axes: [0, 2, 1])              // transpose #6
x = SincNet.maxPool1d(x, kernel: 3)
x = transposed(x, axes: [0, 2, 1])              // transpose #7
x = norm1(x)
x = transposed(x, axes: [0, 2, 1])              // transpose #8
x = leakyRelu(x)

// ... same pattern for layer 2 (transposes #9-#12)
```

**Why this is slow:**
- Each `transposed()` creates a new computation graph node and potentially a new memory layout
- MLX Conv1d and InstanceNorm both expect `(B, T, C)`, so the internal `(B, C, T)` representation forces constant format changes
- The `maxPool1d` helper works on `(B, C, T)` but could work on `(B, T, C)` instead

### Issue 6: The `eval()` on line 131 is Redundant

**Location:** `DiarizationPipeline.swift:131`

```swift
let logits = segModel(waveform)
eval(logits)                          // UNNECESSARY - next lines build more graph

let logitsNp = logits[0]
let speakerProbs = PowersetMapping.decode(logitsNp)
let binarized = PowersetMapping.binarize(speakerProbs)
eval(speakerProbs, binarized)         // This eval is sufficient
```

The first `eval(logits)` forces GPU execution before the decode/binarize operations are even added to the computation graph. Without it, MLX would build a single larger graph covering model + decode + binarize and execute it all at once, potentially fusing operations.

### Summary: Where Time Goes

| Phase | Current Behavior | GPU Utilization | CPU Time |
|-------|-----------------|-----------------|----------|
| Segmentation | batch=1, eval per chunk | ~10% | High (data conversion) |
| Speaker Count | Pure CPU Swift loops | 0% | Low |
| Embedding | batch=1, eval per speaker | ~10% | High (maskAudio, conversion) |
| Clustering | Pure CPU (AHC) | 0% | Low |
| Reconstruction | Pure CPU Swift loops | 0% | Low |

**The GPU is idle most of the time**, waiting for CPU to:
- Copy data into MLXArrays
- Process sync barriers from eval()
- Convert results back to Swift arrays
- Run the next iteration's setup

---

## 3. Research: MLX Performance Patterns

### 3.1 Lazy Evaluation and `eval()` Sync Barriers

MLX uses **lazy evaluation**: operations build a computation graph without executing. Actual GPU work only happens when `eval()` is called (explicitly or via `.asArray()`, `print()`, `.item()`).

**Key insight from MLX docs:**
> "There is some fixed overhead with each graph evaluation. On the other hand, letting graphs get too large is also costly."

The recommended sweet spot is **"a few tens of operations to many thousands of operations per evaluation"** -- i.e., one `eval()` per major pipeline stage, not per chunk.

**`async_eval()`** dispatches computation without blocking the CPU. This allows overlapping CPU preparation of the next batch with GPU execution of the current batch. However, any subsequent access to the array's values (`.asArray()`) will block until complete.

### 3.2 Batch Inference

MLX fully supports batched inference. All layers (LSTM, Linear, Conv1d, Conv2d) accept arbitrary batch dimensions. Passing `(B, T, features)` processes all B samples in parallel.

**For LSTM specifically:** Batching is the most important optimization because:
- Each timestep's hidden-to-hidden matmul becomes `(B, 128) @ (128, 128)` instead of `(1, 128) @ (128, 128)`
- The larger matmul better utilizes GPU parallelism
- The sequential dependency across timesteps is inherent and cannot be parallelized, but larger batch dims help fill the GPU's execution units

### 3.3 Unified Memory (No PCIe Transfer)

Apple Silicon has unified memory -- CPU and GPU share the same physical RAM. There is **no PCIe bus transfer** like NVIDIA GPUs. However, `.asArray(Float.self)` still has costs:
1. Forces `eval()` (sync barrier)
2. Copies data from MLXArray's managed buffer into a Swift `[Float]` allocation
3. Breaks the computation graph (subsequent ops can't fuse with prior ones)

**Best practice:** Keep data as `MLXArray` as long as possible. Convert to Swift arrays only when you need CPU-side logic (like clustering).

### 3.4 `compile()` for Kernel Fusion

MLX's `compile()` traces a computation graph and fuses compatible operations into single GPU kernels. The GELU example from docs shows **5x speedup** on M1 Max (3.1ms vs 15.5ms for 100 iterations).

**Limitations:**
- Pure functions only (no side effects, no `eval()` inside)
- First call is slow (JIT compilation); subsequent calls use cached kernel
- Shape changes trigger recompilation (use `shapeless: true` to avoid)
- Tricky with LSTM state

**Candidates in our codebase:** PowersetMapping decode+binarize, FBank.compute (after caching the mel matrix).

### 3.5 Float16

MLX Swift supports `.float16` and `.bfloat16` natively on Apple Silicon. Benefits:
- 2x memory reduction
- Faster compute (Metal natively supports float16)
- Can be applied by converting weights after loading: `$0.asType(.float16)`

**Risk:** Numerical differences may affect DER. Needs validation. **Defer to follow-up.**

### 3.6 LSTM Performance in MLX

MLX's LSTM implementation:
1. Pre-computes input projections for all timesteps: `x = addMM(bias, x, Wx.T)` (single efficient matmul)
2. Loops sequentially through timesteps (inherent sequential dependency)
3. At each step: `ifgo = addMM(ifgo, hidden, Wh.T)`, split into 4 gates, sigmoid/tanh, update

**The fundamental constraint:** LSTM timesteps cannot be parallelized. For 4 BiLSTM layers x ~293 frames = ~2,344 sequential small matmuls. This is inherently slow, but **batching makes each matmul larger and more GPU-efficient**.

---

## 4. Research: CoreML vs MLX

### 4.1 CoreML Does NOT Run LSTMs on Neural Engine

Confirmed across multiple sources:
- [coremltools issue #337](https://github.com/apple/coremltools/issues/337): LSTMs execute on BNNS (CPU backend), not ANE
- [hollance/neural-engine unsupported layers](https://github.com/hollance/neural-engine/blob/master/docs/unsupported-layers.md): explicitly lists RNN/LSTM/GRU as unsupported
- Original poster of coremltools#337 reported CoreML LSTM was **2x slower** than native CPU due to fragmented execution (data transfer between CPU and ANE for surrounding layers)

**Unsupported on ANE:** LSTM, GRU, RNN, dilated convolutions, custom layers, gather ops, pooling with kernel>13

### 4.2 CoreML for ResNet34 (Conv2d)

Conv2d layers ARE well-supported on ANE:
- 3-5x speedup vs CPU for convolution-heavy models
- 4x speedup on Mac M2 (217ms vs 1316ms for matrix ops)

However, if ANY layer in the model is unsupported, the whole model may fall back. A pure ResNet34 (Conv2d + BatchNorm + ReLU + Linear) is fully ANE-compatible, but our segmentation model (PyanNet) mixes Conv1d + LSTM = fragmented execution.

### 4.3 Existing CoreML Port: FluidAudio

[FluidInference/speaker-diarization-coreml](https://huggingface.co/FluidInference/speaker-diarization-coreml) exists:
- Pyannote Community-1 pipeline converted to CoreML
- Reports ~10x CPU speedup, ~20x GPU speedup vs PyTorch
- **However, our PLAN.md notes it's broken: "collapses to 1 speaker, 70.7% DER"**

Likely causes of FluidAudio failure:
- LSTM layers fall back to BNNS with different numerical behavior at FP16
- BiLSTM conversion has known issues ([coremltools#824](https://github.com/apple/coremltools/issues/824))
- `batch_first=True` not supported ([coremltools#757](https://github.com/apple/coremltools/issues/757))
- Dynamic sinc filter computation (ParamSincFB) is problematic for tracing

### 4.4 Conclusion: Stay with MLX

| Aspect | MLX | CoreML |
|--------|-----|--------|
| LSTM execution | GPU (Metal) | CPU (BNNS fallback) |
| Our proven DER | 9.8% (Python baseline) | 70.7% (FluidAudio, broken) |
| Conversion risk | None (safetensors) | High (BiLSTM, dynamic sinc) |
| Debugging | Transparent, matches Python | Black-box scheduler |
| Mixed CNN+LSTM | Consistent GPU | Fragmented CPU/ANE |
| iOS future | macOS only | Cross-platform |

**Verdict:** MLX is the right choice. The performance problem is not MLX itself but how we're using it (batch=1, excessive sync barriers, CPU data conversion).

The only future CoreML scenario: convert **only** ResNet34 (embedding model, fully ANE-compatible) while keeping PyanNet on MLX. This is a separate optimization.

---

## 5. Optimization Plan

### Phase 1: Batch Segmentation Inference (HIGHEST IMPACT)

**Expected speedup: 2-4x for segmentation phase**

Instead of processing each 10s chunk through PyanNet one-by-one, batch all chunks into a single `(N, 1, 160000)` tensor and run the model once.

**Current flow:**
```
chunk1 -> GPU -> eval() -> CPU arrays
chunk2 -> GPU -> eval() -> CPU arrays
...
chunkN -> GPU -> eval() -> CPU arrays
```

**Optimized flow:**
```
[chunk1, chunk2, ..., chunkN] -> GPU (batch=N) -> eval() -> CPU arrays
```

Benefits:
- 1 eval() instead of N (eliminates N-1 sync barriers)
- LSTM matmuls become `(N, 128) @ (128, 128)` instead of `(1, 128) @ (128, 128)`
- GPU utilization increases from ~10% to ~50-80%
- Single GPU kernel launch instead of N

### Phase 2: Batch Embedding Extraction (HIGH IMPACT)

**Expected speedup: 3-5x for embedding phase**

Collect all active speaker audio segments, pad to equal length, run FBank and ResNet34 in a single batched call.

**Current flow:**
```
for each chunk:
  for each speaker:
    maskAudio (CPU) -> FBank (GPU) -> ResNet34 (GPU) -> eval() -> CPU
```

**Optimized flow:**
```
collect all active segments (CPU)
pad to max length
batch FBank (GPU, batch=M)
batch ResNet34 (GPU, batch=M)
single eval()
convert all embeddings to CPU
```

### Phase 3: Cache Constant Computations (MEDIUM IMPACT)

**Expected speedup: 5-10% per inference call**

- Cache mel filterbank matrix (compute once, reuse)
- Precompute sinc filters after weight loading

### Phase 4: Reduce SincNet Transposes (LOW-MEDIUM IMPACT)

**Expected speedup: 5-10%**

Restructure SincNet to stay in `(B, T, C)` format throughout, eliminating ~8 unnecessary transposes per forward pass.

### Combined Expected Impact

| Phase | Speedup | Cumulative |
|-------|---------|------------|
| Phase 1: Batch segmentation | 2-4x | 2-4x |
| Phase 2: Batch embeddings | 1.5-2x overall | 3-6x |
| Phase 3: Cache constants | 1.05-1.1x | 3.2-6.6x |
| Phase 4: Reduce transposes | 1.05-1.1x | 3.3-7.3x |

Current: ~5x real-time. Target after optimization: **~0.7-1.5x real-time**.

---

## 6. Detailed Code Changes

### 6.1 Phase 1: Batch Segmentation

**File:** `Sources/AxiiDiarization/Pipeline/DiarizationPipeline.swift`
**Method:** `segmentChunks(audio:)`

**Current code (lines 118-160):**
```swift
func segmentChunks(audio: [Float]) -> [ChunkData] {
    let windowSamples = Int(windowDuration * Double(sampleRate))
    let stepSamples = Int(windowDuration * stepRatio * Double(sampleRate))
    var chunks = [ChunkData]()

    var offset = 0
    while offset < audio.count {
        var chunkAudio = [Float](repeating: 0, count: windowSamples)
        let end = min(offset + windowSamples, audio.count)
        for i in offset..<end { chunkAudio[i - offset] = audio[i] }

        let waveform = MLXArray(chunkAudio).reshaped([1, 1, windowSamples])
        let logits = segModel(waveform)
        eval(logits)

        let logitsNp = logits[0]
        let speakerProbs = PowersetMapping.decode(logitsNp)
        let binarized = PowersetMapping.binarize(speakerProbs)
        eval(speakerProbs, binarized)

        let numFrames = speakerProbs.shape[0]
        var probsArr = [[Float]](repeating: [Float](repeating: 0, count: numLocalSpeakers), count: numFrames)
        var binArr = [[Float]](repeating: [Float](repeating: 0, count: numLocalSpeakers), count: numFrames)

        let spFlat: [Float] = speakerProbs.reshaped([-1]).asArray(Float.self)
        let binFlat: [Float] = binarized.reshaped([-1]).asArray(Float.self)
        for f in 0..<numFrames {
            for s in 0..<numLocalSpeakers {
                probsArr[f][s] = spFlat[f * numLocalSpeakers + s]
                binArr[f][s] = binFlat[f * numLocalSpeakers + s]
            }
        }

        chunks.append(ChunkData(
            offsetSamples: offset, probs: probsArr, binarized: binArr
        ))

        offset += stepSamples
    }

    return chunks
}
```

**Replacement approach:**
```swift
func segmentChunks(audio: [Float]) -> [ChunkData] {
    let windowSamples = Int(windowDuration * Double(sampleRate))
    let stepSamples = Int(windowDuration * stepRatio * Double(sampleRate))

    // 1. Collect all chunk offsets
    var offsets = [Int]()
    var offset = 0
    while offset < audio.count {
        offsets.append(offset)
        offset += stepSamples
    }
    let numChunks = offsets.count
    guard numChunks > 0 else { return [] }

    // 2. Build batched waveform tensor on CPU (single flat array, no per-sample loop)
    var batchAudio = [Float](repeating: 0, count: numChunks * windowSamples)
    for (ci, off) in offsets.enumerated() {
        let end = min(off + windowSamples, audio.count)
        let copyCount = end - off
        batchAudio.withUnsafeMutableBufferPointer { dst in
            audio.withUnsafeBufferPointer { src in
                dst.baseAddress!.advanced(by: ci * windowSamples)
                    .update(from: src.baseAddress!.advanced(by: off), count: copyCount)
            }
        }
    }

    // 3. Single batched model call (batch=numChunks)
    let waveform = MLXArray(batchAudio).reshaped([numChunks, 1, windowSamples])
    let logits = segModel(waveform)  // (numChunks, T, 7)

    // 4. Decode and binarize ALL chunks at once (no eval between model and decode)
    var allProbs = [MLXArray]()
    var allBin = [MLXArray]()
    for ci in 0..<numChunks {
        let chunkLogits = logits[ci]  // (T, 7) - slicing is lazy, no eval
        let probs = PowersetMapping.decode(chunkLogits)
        let bin = PowersetMapping.binarize(probs)
        allProbs.append(probs)
        allBin.append(bin)
    }

    // 5. Single eval for everything
    eval(allProbs + allBin)

    // 6. Convert to Swift arrays (one batch of conversions)
    var chunks = [ChunkData]()
    for ci in 0..<numChunks {
        let numFrames = allProbs[ci].shape[0]
        let spFlat: [Float] = allProbs[ci].reshaped([-1]).asArray(Float.self)
        let binFlat: [Float] = allBin[ci].reshaped([-1]).asArray(Float.self)

        var probsArr = [[Float]](repeating: [Float](repeating: 0, count: numLocalSpeakers), count: numFrames)
        var binArr = [[Float]](repeating: [Float](repeating: 0, count: numLocalSpeakers), count: numFrames)
        for f in 0..<numFrames {
            for s in 0..<numLocalSpeakers {
                probsArr[f][s] = spFlat[f * numLocalSpeakers + s]
                binArr[f][s] = binFlat[f * numLocalSpeakers + s]
            }
        }

        chunks.append(ChunkData(offsetSamples: offsets[ci], probs: probsArr, binarized: binArr))
    }

    return chunks
}
```

**Key changes:**
- `offsets` collected first, then single batch built
- `memcpy`-style copy instead of per-sample loop
- `segModel()` called once with `(N, 1, 160000)` instead of N times with `(1, 1, 160000)`
- Redundant `eval(logits)` on line 131 eliminated -- decode/binarize added to same graph
- Single `eval()` call at the end for all chunks
- `.asArray()` conversions happen after all GPU work is done

**Memory consideration:** For a 2-minute audio file, N=12 chunks x 160,000 samples x 4 bytes = ~7.7 MB for the batch tensor. Well within GPU memory limits.

For very long audio files (>30 minutes), process in batches of 16-32 chunks to limit memory:
```swift
let batchSize = 16
for batchStart in stride(from: 0, to: numChunks, by: batchSize) {
    let batchEnd = min(batchStart + batchSize, numChunks)
    // ... process this batch
}
```

### 6.2 Phase 2: Batch Embedding Extraction

**File:** `Sources/AxiiDiarization/Pipeline/DiarizationPipeline.swift`
**Method:** `extractChunkEmbeddings(audio:chunks:)`

**Current code (lines 189-228):** Processes each speaker in each chunk sequentially.

**Replacement approach:**
```swift
func extractChunkEmbeddings(
    audio: [Float], chunks: [ChunkData]
) -> ([[([Float])?]], [[Bool]]) {
    let windowSamples = Int(windowDuration * Double(sampleRate))
    let nChunks = chunks.count
    var valid = [[Bool]](repeating: [Bool](repeating: false, count: numLocalSpeakers), count: nChunks)
    var embeddings = [[([Float])?]](
        repeating: [([Float])?](repeating: nil, count: numLocalSpeakers), count: nChunks
    )

    // 1. Collect all active speaker audio segments on CPU
    struct EmbJob {
        let chunkIdx: Int
        let speakerIdx: Int
        let audio: [Float]
    }

    var jobs = [EmbJob]()
    for (c, chunk) in chunks.enumerated() {
        let end = min(chunk.offsetSamples + windowSamples, audio.count)
        let chunkAudio = Array(audio[chunk.offsetSamples..<end])
        let frameShift = windowDuration / Double(chunk.binarized.count)

        for s in 0..<numLocalSpeakers {
            let activity = chunk.binarized.map { $0[s] }
            let meanActivity = activity.reduce(0, +) / Float(activity.count)
            guard meanActivity >= minActiveRatio else { continue }

            var activeAudio = maskAudio(
                audio: chunkAudio, frameMask: activity, frameShift: frameShift
            )
            let minSamples = Int(Double(sampleRate) * 0.5)
            if activeAudio.count < minSamples {
                activeAudio += [Float](repeating: 0, count: minSamples - activeAudio.count)
            }

            jobs.append(EmbJob(chunkIdx: c, speakerIdx: s, audio: activeAudio))
        }
    }

    guard !jobs.isEmpty else { return (embeddings, valid) }

    // 2. Compute FBank for all jobs, collect as MLXArrays
    var fbankArrays = [MLXArray]()
    var maxFrames = 0
    for job in jobs {
        let fb = FBank.computeCentered(MLXArray(job.audio))  // (1, T_i, 80) - lazy
        fbankArrays.append(fb)
        // We need to know frame counts to pad -- eval the shapes
    }
    // Eval all fbanks at once
    eval(fbankArrays)

    // Find max frames for padding
    for fb in fbankArrays {
        maxFrames = max(maxFrames, fb.shape[1])
    }

    // 3. Pad and stack into batch
    var paddedFbanks = [MLXArray]()
    for fb in fbankArrays {
        let T = fb.shape[1]
        if T < maxFrames {
            let pad = MLXArray.zeros([1, maxFrames - T, 80])
            paddedFbanks.append(concatenated([fb, pad], axis: 1))
        } else {
            paddedFbanks.append(fb)
        }
    }
    let batchFbank = concatenated(paddedFbanks, axis: 0)  // (M, maxFrames, 80)

    // 4. Single batched ResNet34 call
    let batchEmb = embModel(batchFbank)  // (M, 256)
    eval(batchEmb)

    // 5. Extract results
    for (i, job) in jobs.enumerated() {
        let embArray: [Float] = batchEmb[i].asArray(Float.self)
        embeddings[job.chunkIdx][job.speakerIdx] = embArray
        valid[job.chunkIdx][job.speakerIdx] = true
    }

    return (embeddings, valid)
}
```

**Key changes:**
- CPU work (maskAudio, activity check) done first in a collection pass
- All FBanks computed and eval'd in a single batch
- All fbanks padded to same length and stacked
- Single ResNet34 call with batch=M (M = total active speakers)
- Single eval() for the entire embedding extraction

**Note on FBank batching:** FBank.compute currently works on a 1D waveform. The `computeCentered` wraps it with batch dim. We compute fbanks individually (each has different length due to different active durations), then pad and stack. An alternative optimization is to make FBank itself batch-aware, but padding + stacking is simpler.

### 6.3 Phase 3: Cache Mel Filterbank Matrix

**File:** `Sources/AxiiDiarization/Audio/FBank.swift`

**Current code:** `kaldiMelFilterbank()` called inside `compute()` every time.

**Change:** Add a cached static property.

```swift
public struct FBank {
    // ... existing constants ...

    /// Cached mel filterbank matrix (computed once on first use)
    private static var _cachedMelFilters: MLXArray?

    private static var cachedMelFilters: MLXArray {
        if let cached = _cachedMelFilters { return cached }
        let nyquist = Float(sampleRate) / 2.0
        var fftSize = 1
        let frameLength = Int(Float(sampleRate) * frameLengthMs / 1000.0)
        while fftSize < frameLength { fftSize *= 2 }
        let filters = kaldiMelFilterbank(
            numMelBins: numMelBins, fftSize: fftSize,
            sampleRate: sampleRate, lowFreq: lowFreq, highFreq: nyquist
        )
        _cachedMelFilters = filters
        return filters
    }

    public static func compute(_ waveform: MLXArray) -> MLXArray {
        // ... existing frame extraction code ...

        // Replace:
        //   let melFilters = kaldiMelFilterbank(...)
        // With:
        let melFilters = cachedMelFilters

        // ... rest unchanged ...
    }
}
```

### 6.4 Phase 3: Cache Sinc Filters

**File:** `Sources/AxiiDiarization/Models/SincNet.swift`

**Add to `ParamSincFB`:**

```swift
public class ParamSincFB: Module {
    // ... existing properties ...

    /// Cached precomputed filters (set after weight loading)
    var cachedFilters: MLXArray?

    /// Call after loading weights to precompute and cache the sinc filters.
    func precomputeFilters() {
        let low = minLowHz + abs(lowHz)
        let high = clip(
            low + minBandHz + abs(bandHz),
            min: MLXArray(Float(0)),
            max: MLXArray(sampleRate / 2.0)
        )
        let band = squeezed(high - low, axis: 1)

        let ftLow = matmul(low, nBuffer)
        let ftHigh = matmul(high, nBuffer)

        let bpLeft = ((sin(ftHigh) - sin(ftLow)) / (nBuffer / 2)) * windowBuffer
        let bpCenter = 2 * expandedDimensions(band, axis: 1)
        let revIdx = MLXArray(Array(Swift.stride(from: Int32(halfKernel - 1), through: 0, by: -1)))
        let bpRight = bpLeft.take(revIdx, axis: 1)

        let bpLeftOdd = ((cos(ftLow) - cos(ftHigh)) / (nBuffer / 2)) * windowBuffer
        let bpCenterOdd = MLXArray.zeros([cutoff, 1])
        let bpRightOdd = -bpLeftOdd.take(revIdx, axis: 1)

        var bandPassCos = concatenated([bpLeft, bpCenter, bpRight], axis: 1)
        var bandPassSin = concatenated([bpLeftOdd, bpCenterOdd, bpRightOdd], axis: 1)

        let bandExpanded = 2 * expandedDimensions(band, axis: 1)
        bandPassCos = bandPassCos / bandExpanded
        bandPassSin = bandPassSin / bandExpanded

        var filters = concatenated([bandPassCos, bandPassSin], axis: 0)
        filters = expandedDimensions(filters, axis: -1)
        eval(filters)
        self.cachedFilters = filters
    }

    public func callAsFunction(_ waveform: MLXArray) -> MLXArray {
        // Use cached filters if available, otherwise compute dynamically
        let filters: MLXArray
        if let cached = cachedFilters {
            filters = cached
        } else {
            // ... existing computation (kept as fallback) ...
        }

        let x = transposed(waveform, axes: [0, 2, 1])
        let out = conv1d(x, filters, stride: convStride)
        return transposed(out, axes: [0, 2, 1])
    }
}
```

**Wire up in `DiarizationPipeline.init`:**

```swift
public init(segWeightsPath: String, embWeightsPath: String) throws {
    self.segModel = PyanNet()
    self.embModel = ResNet34Embedding()
    try WeightLoader.load(path: segWeightsPath, into: segModel)
    try WeightLoader.load(path: embWeightsPath, into: embModel)

    // Precompute sinc filters now that weights are loaded
    segModel.sincnet.sincfb.precomputeFilters()
}
```

This requires either making `sincnet` and `sincfb` accessible from PyanNet, or adding a `precomputeFilters()` method to PyanNet that delegates down.

### 6.5 Phase 4: Reduce SincNet Transposes

**File:** `Sources/AxiiDiarization/Models/SincNet.swift`

The key insight: MLX Conv1d and InstanceNorm both expect `(B, T, C)`. The internal `(B, C, T)` representation is only used by `maxPool1d`. If we rewrite `maxPool1d` to work on `(B, T, C)`, we can eliminate most transposes.

**New `maxPool1d` operating on `(B, T, C)` format:**

```swift
/// Max pool over time dimension. x: (B, T, C) -> (B, T//kernel, C)
static func maxPool1d(_ x: MLXArray, kernel: Int) -> MLXArray {
    let shape = x.shape
    let B = shape[0]
    let T = shape[1]
    let C = shape[2]
    let tTrimmed = (T / kernel) * kernel
    let trimmed = x[0..., 0..<tTrimmed, 0...]
    let reshaped = trimmed.reshaped([B, tTrimmed / kernel, kernel, C])
    return reshaped.max(axis: 2)
}
```

**Simplified SincNet forward pass:**

```swift
public func callAsFunction(_ waveform: MLXArray) -> MLXArray {
    // waveform: (B, 1, samples) -> (B, samples, 1) for InstanceNorm
    var x = transposed(waveform, axes: [0, 2, 1])  // transpose #1
    x = wav_norm(x)
    // Back to (B, 1, samples) for sincfb which outputs (B, 80, T)
    x = transposed(x, axes: [0, 2, 1])              // transpose #2

    // Layer 0: SincFB outputs (B, 80, T) -> transpose to (B, T, 80)
    x = sincfb(x)
    x = abs(x)
    x = transposed(x, axes: [0, 2, 1])              // transpose #3
    // Now in (B, T, C) -- stay here for the rest
    x = SincNet.maxPool1d(x, kernel: 3)  // (B, T, C) version
    x = norm0(x)
    x = leakyRelu(x)

    // Layer 1: Conv1d expects (B, T, C), outputs (B, T-4, C)
    x = conv1(x)
    x = SincNet.maxPool1d(x, kernel: 3)
    x = norm1(x)
    x = leakyRelu(x)

    // Layer 2: same
    x = conv2(x)
    x = SincNet.maxPool1d(x, kernel: 3)
    x = norm2(x)
    x = leakyRelu(x)

    // Output needs to be (B, 60, T) for PyanNet compatibility
    return transposed(x, axes: [0, 2, 1])            // transpose #4
}
```

**Result:** 4 transposes instead of 12. The output transpose (#4) could also be eliminated if PyanNet's LSTM input is adjusted, but that changes the interface.

**Actually, looking at PyanNet.swift line 70:**
```swift
x = transposed(x, axes: [0, 2, 1])  // (B, 60, T) -> (B, T, 60)
```

If SincNet already outputs `(B, T, 60)`, this transpose in PyanNet is also eliminated. Change SincNet to output `(B, T, C)` and remove the transpose in PyanNet:

```swift
// PyanNet.swift - updated
public func callAsFunction(_ waveform: MLXArray) -> MLXArray {
    // SincNet now outputs (B, T, 60) directly
    var x = sincnet(waveform)

    // No transpose needed - already (B, T, 60)
    // x = transposed(x, axes: [0, 2, 1])  // REMOVED

    x = lstm(x)
    x = relu(linear0(x))
    x = relu(linear1(x))
    x = classifier(x)
    return log(softmax(x, axis: -1))
}
```

**Total transposes eliminated: 9** (from 13 to 4, and one of those 4 is the initial waveform format for InstanceNorm which might also be avoidable).

---

## 7. References

### MLX Documentation
- [MLX Lazy Evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html) -- eval() semantics, sync barriers
- [MLX Compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html) -- kernel fusion, 5x speedup examples
- [MLX Unified Memory](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html) -- no PCIe transfer, but eval costs
- [MLX Swift GitHub](https://github.com/ml-explore/mlx-swift) -- source code, LSTM implementation
- [MLX Swift LSTM docs](https://swiftpackageindex.com/ml-explore/mlx-swift/main/documentation/mlxnn/lstm) -- API reference
- [MLX eval vs async_eval discussion](https://github.com/ml-explore/mlx/discussions/1571)
- [MLX CPU/GPU Synchronization](https://github.com/ml-explore/mlx/issues/2391)

### CoreML and Neural Engine
- [CoreML LSTMs run on BNNS, not ANE](https://github.com/apple/coremltools/issues/337) -- confirmed by Apple collaborator
- [ANE unsupported layers](https://github.com/hollance/neural-engine/blob/master/docs/unsupported-layers.md) -- LSTM, GRU, dilated conv
- [Deploying Transformers on ANE](https://machinelearning.apple.com/research/neural-engine-transformers) -- ANE-compatible ops
- [BiLSTM conversion issues](https://github.com/apple/coremltools/issues/824)
- [batch_first LSTM not supported](https://github.com/apple/coremltools/issues/757)
- [PyTorch to CoreML workflow](https://apple.github.io/coremltools/docs-guides/source/convert-pytorch-workflow.html)

### Speaker Diarization on Apple Silicon
- [FluidInference/speaker-diarization-coreml](https://huggingface.co/FluidInference/speaker-diarization-coreml) -- existing CoreML port
- [FluidInference/FluidAudio](https://github.com/FluidInference/FluidAudio) -- Swift SDK

### Performance Benchmarks
- [Benchmarking On-Device ML with MLX](https://arxiv.org/html/2510.18921v1) -- M1/M2/M3 benchmarks
- [Exploring LLMs with MLX on M5](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) -- 4x speedup over M4
- [MLX ResNet training speed](https://github.com/ml-explore/mlx/issues/2770) -- ~2x slower than PyTorch for training
- [MLX vs CoreML comparison](https://byby.dev/apple-mlx-vs-coreml) -- tradeoff overview
- [WWDC 2025 - Get Started with MLX](https://developer.apple.com/videos/play/wwdc2025/315/)
- [WWDC 2025 - Explore LLMs on Apple Silicon with MLX](https://developer.apple.com/videos/play/wwdc2025/298/)
- [On-device ML Research with MLX and Swift](https://www.swift.org/blog/mlx-swift/) -- swift.org official blog

### ANE Access from MLX
- [ANE support request for MLX](https://github.com/ml-explore/mlx/issues/18) -- not supported, GPU/CPU only
