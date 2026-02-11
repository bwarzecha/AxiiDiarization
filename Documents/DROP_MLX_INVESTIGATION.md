# Drop MLX Dependency: Investigation Report

## Goal

Replace MLX Swift (macOS-only Metal GPU) with Accelerate/vDSP (iOS-compatible CPU) for FFT operations in NeMoFBank and FBank. This would enable iPhone deployment.

## Baseline (HEAD, MLX-based)

Mean DER: **6.4%** across 7 VoxConverse files.

| File  | Category | GT Spk | Pred Spk | DER   |
|-------|----------|--------|----------|-------|
| akthc | simple   | 2      | 3        | 5.7%  |
| ampme | simple   | 3      | 3        | 4.5%  |
| afjiv | medium   | 5      | 6        | 9.2%  |
| aisvi | medium   | 8      | 8        | 4.2%  |
| cjfer | hard     | 15     | 15       | 10.7% |
| ldnro | hard     | 15     | 15       | 5.2%  |
| wewoz | hard     | 12     | 12       | 5.0%  |

## What Was Changed

Rewrote two files replacing MLX FFT with Accelerate/vDSP:

1. **NeMoFBank.swift** (segmentation mel features for Sortformer)
   - `MLXFFT.rfft()` -> `vDSP_fft_zrip()` (split-complex real FFT)
   - `abs(spectrum) ** 2` -> `realp[k]*realp[k] + imagp[k]*imagp[k]`
   - `MLXArray` Hann window -> `vDSP_hann_window()`
   - `matmul()` -> `cblas_sgemm()`
   - `mean()/sqrt()` -> `vDSP_meanv()/vDSP_svesq()`
   - Reflect padding: manual Swift array operations

2. **FBank.swift** (embedding features for ResNet34CoreML)
   - Same FFT replacement as NeMoFBank
   - Hamming window: manual cosf() formula
   - Mean centering: `vDSP_meanv()` with stride

Also removed PyanNet/MLX-only code (6 files), simplified pipeline to Sortformer-only path.

## Result After Change

Mean DER: **13.2%** (regression of +6.8%)

| File  | Category | GT Spk | Pred Spk | DER    | Delta  |
|-------|----------|--------|----------|--------|--------|
| akthc | simple   | 2      | **3**    | 14.2%  | +8.5%  |
| ampme | simple   | 3      | 3        | 7.8%   | +3.3%  |
| afjiv | medium   | 5      | 6        | 8.6%   | -0.6%  |
| aisvi | medium   | 8      | 9        | 5.9%   | +1.7%  |
| cjfer | hard     | 15     | 10       | 12.8%  | +2.1%  |
| ldnro | hard     | 15     | 13       | 6.6%   | +1.4%  |
| wewoz | hard     | 12     | **8**    | 36.4%  | +31.4% |

Two files dominate the regression: **akthc** and **wewoz**.

## Root Cause Analysis

### Numerical Comparison (NeMoFBank: Accelerate vs PyTorch Reference)

Built a comprehensive comparison tool (`eval/compare_mel.py`) that computes the Python PyTorch reference at every pipeline stage and compares against Swift binary dumps.

Results on a 10s test chunk:

| Stage        | Max Abs Diff | Mean Abs Diff | Status |
|--------------|-------------|---------------|--------|
| power_spec   | 6.1e-5      | 1.0e-7        | OK     |
| mel_spec     | 1.4e-6      | 3.8e-9        | OK     |
| log_mel      | 3.6e-4      | 1.2e-6        | WARN   |
| normalized   | 2.8e-4      | 6.0e-7        | WARN   |

**Key finding:** The `log()` function amplifies near-zero mel bin differences by ~260x. Mel bins 0, 1, 7 (lowest frequency, near-zero energy) have tiny absolute differences that become large after log().

### Power Spectrum: `abs(spectrum)**2` vs `real^2 + imag^2`

The old MLX code computes power as `abs(spectrum) ** 2`, which internally does `sqrt(real^2 + imag^2)` then squares it. This introduces a sqrt round-trip error of ~6.1e-5 at the power spectrum level. The new Accelerate code computes `real^2 + imag^2` directly (mathematically more correct). However, the Sortformer model was trained on PyTorch features which also use `abs()**2`, so the MLX error pattern was implicitly "expected" by the model.

### Cascade Effect

The small mel feature differences (~2.8e-4 normalized) cascade through:
1. Slightly different Sortformer sigmoid outputs
2. Different binarized speaker activities (threshold crossings flip)
3. Different audio regions extracted for embedding
4. Different FBank features -> different speaker embeddings
5. Different clustering decisions (cosine distance near 0.5 threshold)
6. Phantom or missing speakers

### Window-Dependent Regression

For akthc specifically:
- **Single 120s window:** correctly detects 2 speakers (no regression)
- **30s windows with 50% overlap:** detects 3 speakers (phantom speaker)

This confirms the issue is in multi-window boundary handling. The overlapping windows produce slightly different segmentation for the same audio region, and when merged, these inconsistencies create phantom clusters.

## Attempted Fixes

### 1. CoreML Mel Feature Model

Created a CoreML model (`nemo_mel_features.mlpackage`) encoding the exact PyTorch NeMo mel computation (preemphasis -> STFT -> mel filterbank -> log -> normalization).

**Result:** Mean DER 13.4% - essentially identical to vDSP (13.2%).

The CoreML model actually had *larger* error from PyTorch reference (max 1.685e-3) compared to vDSP (max 2.8e-4). Different error distribution but similar downstream effect.

**Gotcha discovered:** CoreML MLMultiArray uses padded strides. Shape (1, 80, 3001) had strides [240640, **3008**, 1] instead of expected [240080, 3001, 1]. Required stride-aware data extraction.

### 2. Threshold Sweep (Not Attempted)

The AHC clustering uses a fixed cosine distance threshold of 0.5. Adjusting it could fix akthc (merge the phantom 3rd cluster) but would likely hurt wewoz (already has too few clusters at 8/12).

## Why This Is Hard

1. **Not a single root cause.** The numerical differences are tiny (2.8e-4) but the pipeline amplifies them through a long chain of nonlinear operations.

2. **Two files regress in opposite directions.** akthc needs *more* merging (3->2 speakers), wewoz needs *less* merging (8->12 speakers). No single threshold fixes both.

3. **The "correct" computation doesn't help.** The vDSP code is actually more mathematically correct than MLX (no sqrt round-trip), and the CoreML model encoding exact PyTorch gives the same DER. The model has implicitly adapted to the specific error patterns of its training framework.

4. **Window boundary sensitivity.** The regression disappears with a single large window, confirming the issue is in how overlapping windows interact with the clustering. This is a pipeline robustness issue, not a feature extraction issue.

## Possible Approaches (Not Yet Tried)

1. **Improve clustering robustness:** Use adaptive thresholds, second-pass cluster merging, or silhouette-based stopping criterion instead of fixed 0.5 threshold.

2. **Increase window duration:** Using 60-120s windows reduces boundary effects. Downside: higher memory usage, breaks streaming use case.

3. **Use double-precision FFT:** Compute FFT in Float64 then downcast. May reduce the specific error pattern that causes cascade. Untested.

4. **Embed the power spectrum quirk:** Intentionally compute `sqrt(real^2+imag^2)` then square it, mimicking the MLX/PyTorch `abs()**2` behavior. This would reproduce the exact same rounding pattern.

5. **Ship a CoreML FBank model too:** Create a second CoreML model for Kaldi-compatible features (used by embedding extraction). This eliminates FBank FFT differences. Adds model size/complexity.

6. **Robustify the overlap-add reconstruction:** Instead of simple averaging in overlap regions, use confidence-weighted merging or speaker consistency tracking across windows.

## Files Created During Investigation (Now Reverted)

- `eval/compare_mel.py` - Comprehensive Python vs Swift mel feature comparison
- `eval/convert_mel_coreml.py` - PyTorch -> CoreML mel model converter
- `Sources/AxiiDiarization/Audio/NeMoMelCoreML.swift` - CoreML mel model wrapper
- `Models/nemo_mel_features.mlpackage` - CoreML mel model (6.7MB)

All changes were reverted. The `.mlpackage` model may still exist in Models/ if it wasn't tracked by git.

## Recommendation

The MLX -> Accelerate swap is not a drop-in replacement. The pipeline is sensitive to tiny numerical differences in FFT, and fixing this requires either:
- (a) Making the clustering/reconstruction robust to feature perturbations (significant engineering)
- (b) Reproducing the exact MLX Metal FFT rounding behavior in Accelerate (fragile, unclear if possible)
- (c) Accepting the regression (13.2% vs 6.4%)

Suggest tackling this as a separate effort with focus on **pipeline robustness** (approach a) rather than trying to match MLX numerics.
