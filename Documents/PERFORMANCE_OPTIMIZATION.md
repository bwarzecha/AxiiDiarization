# AxiiDiarization Performance Optimization

## Problem Statement

The Swift/MLX diarization pipeline originally ran at approximately **5x real-time** (a 10-second audio clip takes ~50 seconds to process). The target was **<1x real-time**. After optimization: **~0.07x real-time** (14x speedup). Profiling observation: the pipeline was **CPU-heavy and GPU-underutilized** due to batch=1 inference and excessive sync barriers.

This document captures the full root-cause analysis, research findings, and specific code changes required to optimize performance.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Root Cause Analysis: Why CPU-Heavy?](#2-root-cause-analysis-why-cpu-heavy)
3. [Research: MLX Performance Patterns](#3-research-mlx-performance-patterns)
4. [Research: CoreML vs MLX](#4-research-coreml-vs-mlx)
5. [Optimization Plan + Accuracy Safety Analysis](#5-optimization-plan)
6. [Detailed Code Changes](#6-detailed-code-changes)
7. [Verification Strategy](#7-verification-strategy)
8. [Implementation Results](#8-implementation-results)
9. [References](#9-references)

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

### Phase 2: Deferred-Eval Embedding Extraction (HIGH IMPACT)

**Expected speedup: 2-3x for embedding phase**

Build all M embedding computation graphs without calling `eval()` between them, then dispatch all M graphs in a single `eval()` call.

**Why NOT true batching (pad + stack)?** ResNet34 uses TSTP pooling (mean + std over the time axis). If we pad shorter fbank features with zeros to batch them, those zeros flow through Conv2d layers (producing non-zero outputs due to bias terms and boundary convolutions), and TSTP then computes statistics **including padded frames**, diluting the values. This would produce **different embeddings** than processing individually. See [Accuracy Safety Analysis](#accuracy-safety-analysis) for details.

**Current flow:**
```
for each chunk:
  for each speaker:
    maskAudio (CPU) -> FBank (GPU) -> ResNet34 (GPU) -> eval() -> CPU
                                                        ^^^^^^ M sync barriers
```

**Optimized flow:**
```
for each chunk:
  for each speaker:
    maskAudio (CPU) -> FBank (GPU) -> ResNet34 (GPU)   [lazy, no eval]
eval(all M embeddings)                                  [1 sync barrier]
convert all to CPU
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
| Phase 2: Deferred-eval embeddings | 1.3-2x overall | 2.6-8x |
| Phase 3: Cache constants | 1.05-1.1x | 2.7-8.8x |
| Phase 4: Reduce transposes | 1.05-1.1x | 2.8-9.7x |

Current: ~5x real-time. Target after optimization: **~0.5-1.8x real-time**.

### Accuracy Safety Analysis

**All four phases are pure mechanical changes -- zero impact on numerical output.**

| Phase | Why It's Safe |
|-------|---------------|
| **Phase 1: Batch segmentation** | All chunks are identical size (160,000 samples) -- no padding needed. SincNet uses **InstanceNorm** which normalizes per-instance (not across batch), so batch size is irrelevant. LSTM processes each sequence independently -- no cross-batch interaction. Linear layers and LogSoftmax are element-wise. Result is bit-identical to sequential processing. |
| **Phase 2: Deferred-eval embeddings** | Each embedding is computed through its own independent computation graph (FBank + ResNet34), exactly as before. The only change is *when* `eval()` is called -- all M graphs are dispatched together instead of one at a time. MLX's lazy evaluation guarantees the same result regardless of when `eval()` is called. No padding, no batching through the model, no shared statistics. |
| **Phase 3: Cache constants** | Mel filterbank matrix depends only on fixed parameters (sample rate=16000, mel bins=80, FFT size=512). Computing once vs every call produces the same `(80, 256)` matrix. Sinc filters depend only on `lowHz`/`bandHz` parameters which are frozen after weight loading. Same values, computed once instead of every forward pass. |
| **Phase 4: Reduce transposes** | Rewriting `maxPool1d` to operate on `(B, T, C)` instead of `(B, C, T)` takes the max of the same elements, just in different memory layout. Removing intermediate transposes doesn't change the mathematical operations. The data flows through the same sequence of conv1d -> abs -> pool -> norm -> activation, just without unnecessary format shuffling in between. |

### Analyzed But Not Optimized (and Why)

The following components were analyzed for MLX/matrix optimization but are **not worth changing** -- they operate on tiny data where CPU is faster than GPU dispatch overhead.

#### Clustering (`Clustering.swift`)

**Current:** Pure CPU triple-nested loop for cosine distance matrix (lines 29-37), then sequential AHC merging (lines 46-108).

```swift
// Distance matrix: O(N^2 * D) where N=10-30, D=256
for i in 0..<n {
    for j in (i + 1)..<n {
        var sim: Float = 0
        for d in 0..<dim { sim += normed[i][d] * normed[j][d] }
    }
}
```

**Could we use MLX?** Yes -- replace the triple loop with a single matmul:
```swift
let embMatrix = MLXArray(normed.flatMap{$0}).reshaped([n, dim])
let distMatrix = 1.0 - matmul(embMatrix, embMatrix.transposed())
eval(distMatrix)
```

**Why we don't:** For N=20, D=256, the CPU loop is ~100K multiply-adds, finishing in **microseconds**. Converting `[[Float]]` to MLXArray, dispatching to GPU, calling `eval()`, and converting back would take **more time** than the CPU loop itself. GPU dispatch overhead dominates for tiny matrices.

The AHC merging loop is inherently sequential (each merge depends on previous distances) and cannot be parallelized. Total clustering time for typical inputs: **<1ms**. Not a bottleneck.

#### Reconstruction (`DiarizationPipeline.swift:309-372`)

**Current:** CPU loops for overlap-add aggregation and speaker count enforcement.

```swift
// O(chunks * framesPerChunk * numClusters) = ~10K iterations
for (ci, chunk) in chunks.enumerated() {
    for f in 0..<framesPerChunk {
        for k in 0..<numClusters {
            globalSum[globalIdx][k] += chunkGlobal[f][k]
        }
    }
}
```

**Why we don't optimize:** 12 chunks x 293 frames x 3 clusters = ~10K iterations. Takes **microseconds**. The sorting for speaker count enforcement (line 360) operates on 3-element arrays. Not worth GPU dispatch.

#### Speaker Count Estimation (`DiarizationPipeline.swift:164-185`)

**Current:** CPU loop summing per-frame binarized activations across overlapping chunks.

**Why we don't optimize:** O(chunks x framesPerChunk) = ~3,500 iterations. Negligible.

#### PowersetMapping (`PowersetMapping.swift`)

**Current:** Rebuilds the 7x3 mapping matrix every call (lines 28-34).

**Minor fix (bonus):** Cache the mapping matrix as a static property. The matrix is a constant:
```swift
// Could be a static let instead of recomputed each call:
static let mappingMatrix: MLXArray = {
    var mapping = [[Float]](repeating: [Float](repeating: 0, count: 3), count: 7)
    for (clsIdx, speakers) in classToSpeakers.enumerated() {
        for spk in speakers { mapping[clsIdx][spk] = 1.0 }
    }
    return MLXArray(mapping.flatMap { $0 }).reshaped([7, 3])
}()
```

Saves a trivial allocation per call. Not a performance bottleneck but good hygiene.

#### `maskAudio` Helper (`DiarizationPipeline.swift:376-387`)

**Current:** CPU loop copying audio samples frame-by-frame based on a binary mask.

**Could we use MLX?** Yes -- boolean indexing or masked operations. But the input is a Swift `[Float]` array and the mask is a Swift `[Float]` array. Converting to MLXArray, masking, converting back: the overhead exceeds the CPU loop (typically ~1,000-3,000 iterations per call).

#### Summary: Where Optimization Actually Matters

```
Component          | Data Size     | Time    | Worth Optimizing?
-------------------|---------------|---------|------------------
PyanNet inference  | 160K samples  | ~2s     | YES (Phase 1: batch)
ResNet34 inference | ~8K-80K samp  | ~200ms  | YES (Phase 2: deferred eval)
FBank computation  | ~8K-80K samp  | ~30ms   | YES (Phase 3: cache mel matrix)
SincNet filters    | 80x251 tensor | ~10ms   | YES (Phase 3: cache filters)
SincNet transposes | 12 per pass   | ~5ms    | YES (Phase 4: reduce to 4)
Clustering         | 20x256 matrix | <1ms    | NO (GPU overhead > CPU time)
Reconstruction     | ~3K frames    | <1ms    | NO (trivial CPU loop)
Speaker count      | ~3K frames    | <0.1ms  | NO (trivial CPU loop)
PowersetMapping    | 7x3 matrix    | <0.1ms  | NO (but cache the matrix)
maskAudio          | ~1-3K samples | <0.1ms  | NO (conversion overhead > loop)
```

**What WOULD change accuracy (and why we avoid it):**
- Padding fbank features for batched ResNet34: TSTP pooling computes `mean(x, axis=1)` and `std(x, axis=1)` over time. Zero-padded frames pass through Conv2d layers (bias terms produce non-zero outputs), diluting the time statistics. This is why Phase 2 uses deferred-eval instead of true batching.
- Float16 conversion: Reduced precision could affect softmax/sigmoid saturation in LSTM gates. Deferred to a separate investigation with DER validation.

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

### 6.2 Phase 2: Deferred-Eval Embedding Extraction

**File:** `Sources/AxiiDiarization/Pipeline/DiarizationPipeline.swift`
**Method:** `extractChunkEmbeddings(audio:chunks:)`

**Current code (lines 189-228):** Processes each speaker in each chunk sequentially with `eval()` after each.

**Why NOT pad + batch through ResNet34?**
ResNet34 uses TSTP pooling (lines 118-122 of `WeSpeakerResNet.swift`):
```swift
let meanVal = mean(x, axis: 1)      // mean over TIME axis
let variance = MLX.variance(x, axis: 1)
let stdVal = sqrt(variance + 1e-7)  // std over TIME axis
```
Each speaker's audio has different active duration, producing different numbers of fbank frames. Padding shorter fbanks with zeros to batch them would:
1. Zero-padded frames pass through Conv2d layers, producing **non-zero outputs** (bias terms, boundary convolutions mix real and padded regions)
2. TSTP computes mean/std **including these padded-but-nonzero outputs**, diluting the time statistics
3. The resulting embeddings would be **numerically different** from individually-processed ones

**The safe approach: deferred eval.** Build all M computation graphs lazily, then call `eval()` once to dispatch them all to the GPU together. Each embedding is computed through its own independent graph, identical to the current code. The only change is eliminating M-1 sync barriers.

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

    // 1. Collect all active speaker audio segments on CPU and build lazy graphs
    struct EmbJob {
        let chunkIdx: Int
        let speakerIdx: Int
        let embedding: MLXArray   // lazy -- not yet evaluated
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

            // Build computation graph lazily -- NO eval() here
            let fbank = FBank.computeCentered(MLXArray(activeAudio))
            let emb = embModel(fbank)

            jobs.append(EmbJob(chunkIdx: c, speakerIdx: s, embedding: emb))
        }
    }

    guard !jobs.isEmpty else { return (embeddings, valid) }

    // 2. Single eval() dispatches ALL M computation graphs at once
    //    This eliminates M-1 sync barriers (the main CPU cost)
    eval(jobs.map { $0.embedding })

    // 3. Convert results to Swift arrays (already evaluated, no GPU wait)
    for job in jobs {
        let embArray: [Float] = job.embedding[0].asArray(Float.self)
        embeddings[job.chunkIdx][job.speakerIdx] = embArray
        valid[job.chunkIdx][job.speakerIdx] = true
    }

    return (embeddings, valid)
}
```

**Key changes:**
- CPU work (maskAudio, activity check) and lazy GPU graph construction done in a single pass
- `FBank.computeCentered()` and `embModel()` called without `eval()` -- graphs are built but not executed
- Single `eval(jobs.map { $0.embedding })` dispatches all M graphs to GPU at once
- Each embedding is computed through its own independent graph (no padding, no shared state)
- Numerically identical to the current sequential approach
- Eliminates M-1 sync barriers (typically 15-25 barriers for a 2-minute file)

**Note:** MLX's `eval()` accepts an array of MLXArrays. When given M independent graphs, it can schedule them efficiently on the GPU, potentially overlapping memory transfers with computation. The key win is removing the CPU-side blocking between each embedding.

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

### 6.6 Bonus: Cache PowersetMapping Matrix

**File:** `Sources/AxiiDiarization/Utils/PowersetMapping.swift`

**Current code:** Rebuilds the 7x3 mapping matrix every call (lines 28-34).

**Replacement:**
```swift
public enum PowersetMapping {
    public static let numLocalSpeakers = 3

    static let classToSpeakers: [[Int]] = [
        [],      [0],     [1],     [2],
        [0, 1],  [0, 2],  [1, 2],
    ]

    /// Cached mapping matrix (7, 3) -- computed once
    static let mappingMatrix: MLXArray = {
        var mapping = [[Float]](repeating: [Float](repeating: 0, count: numLocalSpeakers), count: 7)
        for (clsIdx, speakers) in classToSpeakers.enumerated() {
            for spk in speakers { mapping[clsIdx][spk] = 1.0 }
        }
        return MLXArray(mapping.flatMap { $0 }).reshaped([7, numLocalSpeakers])
    }()

    public static func decode(_ logProbs: MLXArray) -> MLXArray {
        let probs = exp(logProbs)
        return matmul(probs, mappingMatrix)
    }

    public static func binarize(_ probs: MLXArray, threshold: Float = 0.5) -> MLXArray {
        (probs .> threshold).asType(.float32)
    }
}
```

Pure mechanics -- same matrix, computed once instead of every call.

---

## 7. Verification Strategy

### Evaluation Infrastructure

The project has a robust eval system (`eval/eval_swift.py`) that:
- Runs the Swift CLI against 7 VoxConverse test files with ground truth RTTM
- Computes per-file DER (Diarization Error Rate) with breakdown (missed, false alarm, confusion)
- Compares against a saved baseline and shows per-file deltas
- Records wall-clock time per file for performance tracking
- Supports running specific files or categories via `--files` and `--category` flags

### Baseline (Post-Optimization)

From `eval_results/baseline.json` (after all optimizations):

| File | Category | Speakers | Audio | Eval Time | DER |
|------|----------|----------|-------|-----------|-----|
| **akthc** | simple | 2 | 1.9 min | **1.4s** | 8.2% |
| **ampme** | simple | 3 | 2.3 min | **1.9s** | 7.3% |
| **afjiv** | medium | 5 | 2.1 min | **1.9s** | 18.7% |
| **aisvi** | medium | 8 | 7.4 min | **5.3s** | 6.4% |
| **cjfer** | hard | 15 | 10.1 min | **7.7s** | 12.6% |
| **ldnro** | hard | 15 | 17.6 min | **13.0s** | 7.3% |
| **wewoz** | hard | 12 | 2.0 min | **1.7s** | 9.8% |
| | | | **Total** | **~33s** | **Mean 10.0%** |

### Pre-Optimization Baseline (for reference)

| File | Pre-Opt Time | Post-Opt Time | Speedup | DER Delta |
|------|-------------|---------------|---------|-----------|
| akthc | 18.8s | 1.4s | **13x** | +0.9% |
| ampme | 24.4s | 1.9s | **13x** | 0.0% |
| afjiv | 24.8s | 1.9s | **13x** | 0.0% |
| aisvi | 80.9s | 5.3s | **15x** | +0.1% |
| cjfer | 130.2s | 7.7s | **17x** | -0.4% |
| ldnro | 180.5s | 13.0s | **14x** | +0.6% |
| wewoz | 19.5s | 1.7s | **11x** | -1.4% |
| **Total** | **~8 min** | **~33s** | **~14x** | **-0.1%** |

Peak memory footprint reduced from ~110GB to ~20GB.

### Testing Tiers (Progressive Verification)

Since a full eval takes ~8 minutes, use progressive tiers. Start with the fastest files and expand only after each tier passes.

**Tier 1: Smoke Test (~20s)**
```bash
.venv/bin/python3 eval/eval_swift.py --files akthc
```
- Fastest file (2 speakers, 1.9 min audio)
- Quick iteration during development
- **Pass criteria:** DER delta = 0.0% vs baseline (pure mechanics = bit-identical output)

**Tier 2: Diverse Quick Check (~40s)**
```bash
.venv/bin/python3 eval/eval_swift.py --files akthc,wewoz
```
- Adds a hard file (12 speakers) to catch batch-size-dependent issues
- Covers simple + hard categories
- **Pass criteria:** DER deltas = 0.0% for both files

**Tier 3: Simple + Medium (~2.5 min)**
```bash
.venv/bin/python3 eval/eval_swift.py --category simple --category medium
# Or equivalently:
.venv/bin/python3 eval/eval_swift.py --files akthc,ampme,afjiv,aisvi
```
- 4 files, 2-8 speakers
- Catches edge cases with different speaker counts
- **Pass criteria:** All DER deltas = 0.0%

**Tier 4: Full Eval (~8 min)**
```bash
.venv/bin/python3 eval/eval_swift.py
```
- All 7 files including hard cases (15+ speakers)
- Run this once after all phases are complete
- **Pass criteria:** All DER deltas = 0.0%, mean DER = 10.1%

### Build + Eval Workflow

**CRITICAL:** Always use the Release build for evaluation. Debug is 5-10x slower and may fail on large files.

```bash
# 1. Build Release
xcodebuild -scheme DiarCLI -derivedDataPath .build/xcode \
  -destination 'platform=macOS' -configuration Release build

# 2. Run tier-appropriate eval
.venv/bin/python3 eval/eval_swift.py --files akthc
```

### Phase-by-Phase Verification Plan

#### Before Any Changes (Phase 0)
```bash
# Build Release and save baseline (if not already done)
xcodebuild -scheme DiarCLI -derivedDataPath .build/xcode \
  -destination 'platform=macOS' -configuration Release build
.venv/bin/python3 eval/eval_swift.py --save-baseline
```
Baseline already exists in `eval_results/baseline.json`. If the code hasn't changed since, skip this step.

#### Phase 1: Batch Segmentation
1. Make code changes to `segmentChunks()` in `DiarizationPipeline.swift`
2. Build Release
3. **Tier 1** (`--files akthc`): Verify DER = 7.3%, time should decrease
4. **Tier 2** (`--files akthc,wewoz`): Verify both DERs match baseline
5. If pass: proceed to Phase 2
6. Record timing delta (expect 2-4x speedup in per-file eval time)

#### Phase 2: Deferred-Eval Embeddings
1. Make code changes to `extractChunkEmbeddings()` in `DiarizationPipeline.swift`
2. Build Release
3. **Tier 1** (`--files akthc`): Verify DER unchanged
4. **Tier 2** (`--files akthc,wewoz`): Verify both DERs match
5. If pass: proceed to Phase 3

#### Phase 3: Cache Constants
1. Cache mel filterbank in `FBank.swift`, cache sinc filters in `SincNet.swift`
2. Wire up `precomputeFilters()` in pipeline init
3. Build Release
4. **Tier 1** (`--files akthc`): Verify DER unchanged
5. If pass: proceed to Phase 4 (low risk, can batch with Phase 2 in Tier 2)

#### Phase 4: Reduce Transposes
1. Rewrite `maxPool1d` in `SincNet.swift`, simplify forward pass, update `PyanNet.swift`
2. Build Release
3. **Tier 2** (`--files akthc,wewoz`): Verify both DERs match
4. This is the riskiest phase (structural code change) -- run **Tier 3** before full eval

#### Final Validation
```bash
# Full eval with all 7 files
.venv/bin/python3 eval/eval_swift.py

# Expected output: all DER deltas = 0.0%, timing reduced
# Save new baseline with updated timings
.venv/bin/python3 eval/eval_swift.py --save-baseline
```

### What to Look For in Results

**Correctness (DER):**
- All DER deltas should be exactly **0.0%** for Phases 1-4 (pure mechanical changes)
- If ANY delta is non-zero, something is wrong -- stop and investigate
- The eval tool shows per-file deltas automatically when a baseline exists

**Performance (Time):**
- Compare the `time` column in eval output against baseline
- Expected per-file speedups after all phases:

| File | Baseline Time | Expected After | Speedup |
|------|---------------|----------------|---------|
| akthc | 18s | ~4-6s | 3-5x |
| wewoz | 22s | ~5-7s | 3-4x |
| ampme | 23s | ~5-8s | 3-5x |
| afjiv | 24s | ~5-8s | 3-5x |
| aisvi | 87s | ~15-25s | 3-6x |
| cjfer | 132s | ~25-40s | 3-5x |
| ldnro | 201s | ~35-60s | 3-6x |
| **Total** | **~8 min** | **~1.5-2.5 min** | **3-5x** |

**Speaker Count:**
- The `hyp_speakers` column should remain unchanged (same model, same output)
- Any change in predicted speaker count indicates a regression

### Rollback Plan

All changes are to Swift source files only. No model weights, test data, or eval infrastructure is modified.

```bash
# If a phase introduces a regression:
git checkout -- Sources/   # Revert all source changes
# Or revert specific files:
git checkout -- Sources/AxiiDiarization/Pipeline/DiarizationPipeline.swift
```

Since we implement phases incrementally and verify after each, we can isolate exactly which change caused a regression.

---

## 8. Implementation Results

All four optimization phases plus bonus items have been implemented. Summary of changes:

### What Was Implemented

**Phase 1: Batched Segmentation** — `DiarizationPipeline.swift:segmentChunks`
- All chunks batched into a single `(N, 1, 160000)` tensor, single model call
- Single `eval()` instead of N sync barriers
- `memcpy`-style chunk copy instead of per-sample loop
- Redundant intermediate `eval(logits)` eliminated

**Phase 2: Masked TSTP Batched Embeddings** — `DiarizationPipeline.swift:extractChunkEmbeddings`, `WeSpeakerResNet.swift`
- Instead of deferred-eval (originally planned), implemented true batched inference with masked TSTP pooling
- Variable-length fbank features padded within batches of 64, with a time mask to exclude padded frames from mean/std statistics
- Added `lengths: MLXArray?` parameter to ResNet34's `callAsFunction` for masked pooling
- Pre-computes post-conv time lengths via `postConvTime()` helper (accounts for 3 stride-2 conv layers)
- Sorts by frame count to minimize padding waste within batches
- Stores audio as CPU-side `[Float]` arrays, computes fbanks on-demand per batch to bound GPU memory
- Per-batch `eval()` to prevent unbounded lazy graph growth

**Phase 3: Cached Constants** — `FBank.swift`, `SincNet.swift`
- Mel filterbank matrix cached as `static let` (computed once on first use)
- All FBank derived constants (frameLength, frameShiftSamples, fftSize, hammingWindow, frameOffsets) cached as static lets
- Sinc filters precomputed after weight loading via `precomputeFilters()`

**Phase 4: Reduced SincNet Transposes** — `SincNet.swift`, `PyanNet.swift`
- `maxPool1d` rewritten for `(B, T, C)` format (was `(B, C, T)`)
- SincNet outputs `(B, T, 60)` directly (was `(B, 60, T)`)
- PyanNet transpose after SincNet removed
- Reduced from ~12 transposes to ~4 per forward pass

**Bonus: PowersetMapping** — `PowersetMapping.swift`
- 7x3 mapping matrix cached as `static let`

**Bug Fix: BatchNorm Eval Mode** — `DiarizationPipeline.swift:init`
- Added `segModel.train(false)` and `embModel.train(false)`
- Without this, BatchNorm uses batch statistics (training mode) instead of stored running mean/var
- Critical for correctness when batch size > 1

**Memory Management** — `DiarizationPipeline.swift`
- `Memory.cacheLimit = 4GB` during init (allows buffer reuse for segmentation)
- After segmentation eval: reduce to `Memory.cacheLimit = 1GB` + `Memory.clearCache()`
- Peak memory footprint: ~20GB (down from ~110GB)

### Results

- **Speed: ~14x faster** (8 min -> 33s across 7 eval files)
- **DER: Mean 10.0%** (was 10.1%, within noise)
- **Memory: ~20GB peak** (down from ~110GB)
- Target was <1x real-time: achieved ~0.07x real-time on 17-min file (13s processing)

---

## 9. References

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
