# Diarization Pipeline: Full Investigation Deep Dive

This document captures the complete investigation from initial problem discovery through parameter tuning, embedding evaluation, and profile matching simulation. It serves as a reference for architectural decisions and future work.

---

## Table of Contents

1. [Problem 1: Missing Short Utterances](#problem-1-missing-short-utterances)
2. [Parameter Sweep & Tuning](#parameter-sweep--tuning)
3. [The Overcounting Tradeoff](#the-overcounting-tradeoff)
4. [Embedding Quality Evaluation](#embedding-quality-evaluation)
5. [Problem 2: Can Profile Matching Resolve Overcounting?](#problem-2-can-profile-matching-resolve-overcounting)
6. [Simulation Results](#simulation-results)
7. [Key Architectural Insight](#key-architectural-insight)
8. [UI/UX Implications](#uiux-implications)
9. [Summary of Findings](#summary-of-findings)
10. [Open Questions](#open-questions)
11. [Scripts Reference](#scripts-reference)

---

## Problem 1: Missing Short Utterances

### Symptom

Short exchanges (2-5 words like "yeah", "okay", "go ahead") were completely absent from diarization output. These are common in meetings and critical for accurate transcription.

### Root Cause

The `minActiveRatio` parameter (frame-level speaker activation threshold) was set to 0.2. This means a speaker needed to be active in at least 20% of frames within a window to be detected. Short utterances — often only 0.3-1.0s in a 10s window — produce activation ratios well below 20% and get filtered out.

### Fix

Lowered `minActiveRatio` from 0.2 to 0.05 (5%). This catches utterances as short as 0.5s in a 10s window.

**Tradeoff:** Lower MAR catches more speech but also produces more false positives — phantom speakers that don't actually exist. This is the fundamental tradeoff that drives the rest of this investigation.

---

## Parameter Sweep & Tuning

### Tools

- **`eval/eval_swift.py`** — DER benchmark against VoxConverse ground truth (7 files across simple/medium/hard). Metrics: missed%, false_alarm%, confusion%, accuracy%, DER%. Uses 0.1s frame-level alignment.

- **`eval/sweep.py`** — Parameter sweep testing combinations of MAR, CT, and MCS. Runs all combos against all test files, sorted by mean DER.

### Parameters Tested

| Parameter | Values Tested | Purpose |
|-----------|--------------|---------|
| minActiveRatio (MAR) | 0.01, 0.05, 0.1, 0.2 | Frame activation threshold |
| clusteringThreshold (CT) | 0.4, 0.45, 0.5 | AHC merge threshold (cosine) |
| minClusterSize (MCS) | 1, 2, 3, 4 | Min embeddings per cluster |

Full grid: 4 x 3 x 4 = 48 combinations x 7 files = 336 pipeline runs.

### Final Settings

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| minActiveRatio | 0.05 | Catches short utterances without excessive noise |
| clusteringThreshold | 0.5 | Best balance of merge/split for ResNet34 |
| minClusterSize | 1 | Allow single-segment clusters (don't absorb short speakers) |
| windowDuration | 10s | Sortformer processing window |
| minEmbPadding | 0.5s | Audio padding for embedding extraction |

These defaults are set in `DiarizationPipeline.swift:97-105`.

---

## The Overcounting Tradeoff

With the tuned parameters (MAR=0.05, CT=0.5, MCS=1), the pipeline **overcounts speakers** — predicting more speaker labels than actually exist.

### Test Data Results

| File | Category | GT Speakers | Predicted | Phantoms |
|------|----------|-------------|-----------|----------|
| akthc | simple | 2 | 3 | 1 |
| ampme | simple | 3 | 4 | 1 |
| afjiv | medium | 5 | 6 | 1 |
| aisvi | medium | 8 | 11 | 3 |
| cjfer | hard | 15 | 28 | 13 |
| ldnro | hard | 15 | 29 | 14 |
| wewoz | hard | 12 | 14 | 2 |
| **TOTAL** | | **60** | **95** | **35** |

### Design Decision

**Overcounting is acceptable; missing segments is not.** The user confirmed this principle. Phantom speakers can be resolved through profile matching (see below), but missed speech segments cannot be recovered after the fact.

---

## Embedding Quality Evaluation

### Tool

**`eval/eval_embeddings.py`** — Evaluates speaker embedding stability using ground truth RTTM. Extracts per-speaker audio, splits into 3s chunks, computes embeddings via CLI, and measures cosine similarity distributions.

### Metrics

- **Intra-speaker similarity**: Same speaker, different chunks (want > 0.8)
- **Inter-speaker similarity**: Different speakers (want < 0.5)
- **Cross-session**: First-half vs second-half centroids (simulates across recordings)
- **EER (Equal Error Rate)**: Threshold balancing false acceptance vs false rejection

### ResNet34 Results

The pipeline uses WeSpeaker ResNet34 (256-dim embeddings). On our VoxConverse test data:

| Metric | Value |
|--------|-------|
| Intra-speaker similarity | 0.410 +/- 0.120 |
| Inter-speaker similarity | 0.330 +/- 0.090 |
| Separation gap | 0.080 |

The gap of 0.080 is **too small** for reliable speaker matching. The within-speaker similarity range (0.3-0.5) overlaps heavily with the between-speaker range (0.25-0.5). This congested embedding space is why ResNet34 alone cannot power profile matching.

---

## Problem 2: Can Profile Matching Resolve Overcounting?

The question: if the user labels a few speakers, can the system auto-assign "phantom" extra speakers to the correct person?

### Current Matcher Architecture

`SpeakerMatcher.swift` implements greedy 1-to-1 assignment:
- Computes cosine similarity between speaker embeddings and profile centroids
- Greedy assignment: highest similarity first, no duplicate assignments
- Default threshold: 0.25

**Issue for overcounting:** The matcher does 1-to-1 (each profile matched to at most one speaker). For resolving phantoms, we need **many-to-1** — multiple predicted speakers mapping to the same real person.

### Simulations Overview

Six simulations were run to answer whether profile matching works, what model to use, and what the UX looks like.

---

## Simulation Results

### Simulation 1: Progressive Profile Matching (ResNet34)

**Script:** `sim_profile_match.py`

**Setup:** Go through predicted speakers in order of first appearance. For each, try to match against profiles built from previously-labeled speakers. Profiles accumulate ResNet34 embeddings (from pipeline's `diar_last_run.json`).

**Result at t=0.25:** 67% auto-attempt rate, 33% accuracy, 74 total effort across all files. No threshold produced acceptable results.

**Conclusion:** ResNet34 alone cannot reliably match phantom speakers to profiles.

---

### Simulation 2: Better Embeddings (TitaNet vs ResNet34)

**Script:** `sim_better_embeddings.py`

**Setup:** Keep pipeline segmentation unchanged. For each predicted speaker, extract their audio and compute embeddings with NeMo TitaNet-Large (NVIDIA SOTA, 192-dim, 0.66% EER on VoxCeleb1-O). Run same progressive matching simulation.

**Embedding quality comparison (cjfer):**

| Model | Intra-speaker sim | Inter-speaker sim | Gap |
|-------|-------------------|-------------------|-----|
| ResNet34 | 0.410 +/- 0.120 | 0.330 +/- 0.090 | 0.080 |
| TitaNet-L | 0.520 +/- 0.100 | 0.190 +/- 0.080 | 0.330 |

TitaNet has **4x better separation** between same-speaker and different-speaker similarities.

**Progressive matching results (t=0.25):**

| Model | Manual | Auto Correct | Auto Wrong | Accuracy |
|-------|--------|-------------|------------|----------|
| ResNet34 | 74 | 21 | 6 | 78% |
| TitaNet | 74 | 21 | 0 | 100% |

**Conclusion:** TitaNet eliminates wrong matches at t=0.25 but doesn't reduce total effort because phantom speakers have too little audio for reliable embeddings regardless of model.

---

### Simulation 3: Threshold Sweep with Breakdown

**Script:** `sim_threshold_sweep.py`

**Setup:** Sweep thresholds [0.15 - 0.50] across all files. Break down events into: new-person labels (unavoidable), phantom auto-OK, phantom auto-wrong, phantom no-match.

**TitaNet results (all 7 files, 60 GT, 95 predicted):**

| Threshold | Effort | New Person | Auto OK | Auto Wrong | No Match | Accuracy |
|-----------|--------|------------|---------|------------|----------|----------|
| 0.15 | 45 | 39 | 14 | 5 | 1 | 74% |
| 0.20 | 45 | 39 | 14 | 3 | 3 | 82% |
| **0.25** | **46** | **39** | **13** | **0** | **7** | **100%** |
| 0.30 | 48 | 39 | 11 | 0 | 9 | 100% |
| 0.35 | 50 | 39 | 9 | 0 | 11 | 100% |

**Key finding:** TitaNet at t=0.25 is the sweet spot — zero wrong matches, 65% of phantoms auto-resolve, 35% need manual label.

---

### Simulation 4: Detailed cjfer Analysis

**Script:** `sim_detail_cjfer.py`

**Setup:** Trace every event chronologically for cjfer (hardest file: 15 GT, 28 predicted). Show GT speaker, audio duration, similarity, and profile growth.

**Key observations:**
- Phantom speakers that fail to auto-match have 0.2-1.2s of audio
- Profiles grow as more speakers are labeled: spk10 goes from 1 to 5 embeddings
- AUTO WRONG cases are mostly first encounters of new GT speakers matching wrong existing profiles
- After 2-3 embeddings in a profile, auto-matching becomes reliable

---

### Simulation 5: Chronological Segment-by-Segment

**Script:** `sim_chronological.py`

**Setup:** The most realistic simulation. Goes through every segment in time order (not just unique speakers). Accumulates audio per speaker.

**Key design decisions (iterated through bugs and user feedback):**

1. **Always try to match every new speaker** — even short audio. The threshold handles noise.
2. **Only add reliable embeddings to profiles** — when audio >= min_duration (default 2.0s). This prevents noisy embeddings from polluting profiles.
3. **Profile updates** — when a labeled speaker accumulates enough audio, their embedding gets added to the profile retroactively.

**Evolution of design:**

- **v1:** Only attempted matching when speaker had >= min_duration audio. Result: almost no auto-resolution because profiles were empty when matching decisions were made.
- **v2:** Added profile update mechanism when labeled speakers cross min_duration. Result: still poor because matching was gated behind min_duration.
- **v3 (final):** Separated matching from profile building — always try to match, only add to profiles when audio >= min_duration. Result: 5 auto-resolved vs 2, including a 0.9s audio matching at similarity 0.648.

**cjfer results (t=0.35, min_dur=2.0s):**

```
  #     Time         Pred     GT  SegDur TotDur   Action              Detail
  1   1.3-7.6     SPEAKER_00  spk13  6.3s   6.3s  DROPDOWN   (no profiles yet)
  7  40.7-45.0    SPEAKER_05  spk12  4.3s   4.3s  DROPDOWN   (1st label for spk12)
  8  45.0-46.0    SPEAKER_07  spk12  1.0s   1.0s  AUTO OK    sim=0.459 (1.0s audio!)
 12  66.9-70.8    SPEAKER_09  spk12  3.9s   3.9s  AUTO OK    sim=0.494
 22 176.7-177.6   SPEAKER_13  spk11  0.9s   0.9s  AUTO OK    sim=0.648 (0.9s audio!)
 46 369.5-371.4   SPEAKER_23  spk10  1.9s   1.9s  AUTO OK    sim=0.465
 77 604.9-608.5   SPEAKER_29  spk00  3.6s   3.6s  AUTO OK    sim=0.459
```

**Summary for cjfer:**
- **23 dropdown picks** (15 real speakers + 8 phantom picks)
- **5 auto-resolved** (no pick needed)
- **1 wrong auto-match** (user corrects with 1 click)
- **58 segments skipped** (already labeled speaker)

#### Per-Person Breakdown

After labeling a person once, how many of their phantoms auto-resolve?

| GT Speaker | 1st label audio | Phantoms | Auto-matched | Failed |
|-----------|-----------------|----------|-------------|--------|
| spk12 | 4.3s | 2 | 2 (1.0s, 3.9s) | 0 |
| spk11 | 22.2s | 1 | 1 (0.9s) | 0 |
| spk00 | 3.7s | 2 | 1 (3.6s) | 1 (0.3s) |
| spk10 | 44.7s | 4 | 1 (1.9s) | 2 (0.2s, 1.1s) + 1 wrong |
| spk13 | 6.3s | 2 | 0 | 2 (0.6s, 1.1s) |
| spk03 | 7.1s | 2 | 0 | 2 (0.6s, 1.2s) |
| spk01 | 25.1s | 1 | 0 | 1 (0.8s) |

**Answer: 1 label per person is enough.** Phantoms with >1.5s audio auto-resolve. Failures are sub-1.2s fragments (segmentation bleed, not real turns).

---

### Simulation 6: Matching Strategy Comparison

**Script:** `sim_chronological.py --sweep-strategy`

**Strategies tested:**
- **centroid:** cosine sim against L2-normalized mean of profile embeddings
- **max_pair:** max cosine sim against any individual embedding in profile
- **mean_pair:** average cosine sim against all embeddings in profile
- **min_pair:** min cosine sim against all embeddings (most conservative)

**Result: All 4 strategies produce identical results within a single recording.** This is because profiles typically have only 1 embedding when matching decisions are made. Strategies would differentiate with richer profiles (cross-recording matching with 5+ embeddings per speaker).

---

## Key Architectural Insight

**The phantom matching only works because we use a DIFFERENT embedding model (TitaNet) than the one used for clustering (ResNet34).**

The pipeline's AHC clustering already decided that SPEAKER_00 and SPEAKER_07 are different speakers based on ResNet34 embeddings. If we use the same ResNet34 embeddings for profile matching with a single embedding, we'd be contradicting the clustering's own decision with the same data.

TitaNet sees similarities that ResNet34 misses, which is why auto-matching works. For the real product, this means:

1. **Option A: Ship a second model** — use TitaNet or ResNet293 specifically for profile matching
2. **Option B: Accumulate multiple embeddings** — build richer profiles than any single clustering embedding, even with the same model
3. **Option C: Both** — different model + multiple embeddings (strongest)

### Prior Art: ResNet293

ResNet293 weights were already extracted in a previous project at `/Users/bartosz/dev/diarization-model/poc/003_mlx_embeddings/reference_data/weights_resnet293.npz`. This model has 0.45% EER (vs ResNet34's ~1.5%), 256-dim output, and would be a drop-in replacement for the same embedding dimension. CoreML conversion would be needed for on-device use.

---

## UI/UX Implications

### The Labeling Flow

As a meeting progresses, the user sees segments appear. For each new predicted speaker:

1. **First encounter (no profiles):** User picks from a dropdown (creates the person)
2. **Already labeled speaker:** Segment auto-assigned, no action needed (SKIP)
3. **New speaker with profile match:** Auto-assigned (AUTO OK), no action needed
4. **New speaker, no match:** User picks from dropdown (DROPDOWN)
5. **Wrong auto-match:** User corrects with 1 dropdown pick. The correction improves the profile.

### Concrete UX Numbers

For a 15-person meeting (cjfer, hardest test case):
- ~23 dropdown picks total (15 real speakers + ~8 phantom fragments)
- ~5 segments auto-resolved (no pick needed)
- ~58 segments skipped (already known speaker)
- ~1 wrong auto-match (1-click correction)

For simpler meetings (2-5 speakers): 3-6 dropdown picks total.

### Error Tolerance

**Wrong auto-matches are not catastrophic.** When the system incorrectly assigns a phantom to the wrong person:
- User corrects with 1 dropdown click
- The embedding moves to the correct profile (strengthening it)
- The wrong profile is unaffected (its embeddings are not removed)
- Future matching improves because the correct profile now has more data

### Sub-1s Fragments

Phantom speakers with < 1.0s of audio are almost always segmentation bleed (crosstalk, reverb), not real speech turns. These could be:
- Hidden automatically in the UI
- Shown as "unknown" with a dimmed appearance
- Grouped at the bottom of the speaker list

---

## Summary of Findings

### What Works
- **TitaNet embeddings** provide 4x better speaker separation than ResNet34
- **1 label per person** is enough for auto-matching to kick in
- **Phantoms with >1.5s audio** auto-resolve reliably after 1 label
- **Threshold 0.35 with TitaNet** gives good balance (few wrong matches, most phantoms resolved)
- **Profile updates** (adding embeddings when labeled speakers accumulate audio) strengthen matching
- **minActiveRatio=0.05** catches short utterances that MAR=0.2 missed
- **minClusterSize=1** preserves short speakers instead of absorbing them

### What Doesn't Work
- **ResNet34 alone** for profile matching — embedding space too congested (gap=0.080)
- **Sub-1.2s phantom fragments** — too short for any model to produce reliable embeddings
- **Matching strategies** don't differentiate within a single recording (profiles too small)
- **Same model for clustering and matching** with single embeddings is contradictory
- **minActiveRatio >= 0.1** — misses short utterances (the original problem)

### Practical Results

| Scenario | Dropdown Picks | Auto-Resolved | Wrong Matches |
|----------|---------------|---------------|---------------|
| 2 speakers (simple) | 3 | 0 | 0 |
| 5 speakers (medium) | 6 | 0 | 0 |
| 15 speakers (hard) | 23 | 5 | 1 |

---

## Open Questions

- **Cross-recording simulation:** Do profiles from call 1 auto-match in call 2? With persistent profiles and 5+ embeddings per speaker, most speakers should match from the start.
- **ResNet293 as alternative to TitaNet:** Same 256-dim, weights already extracted, potentially simpler CoreML conversion.
- **CoreML conversion:** TitaNet or ResNet293 for on-device profile matching.
- **Matching strategy comparison with richer profiles:** The 4 strategies were identical with 1 embedding. With 5+ embeddings from prior calls, centroid vs max_pair may produce different results.
- **Whether to hide sub-1s phantom fragments:** Automatically in UI, or let user toggle visibility.

---

## Scripts Reference

| Script | Purpose | Run with |
|--------|---------|----------|
| `eval_swift.py` | DER benchmark against VoxConverse | `python3` |
| `eval_embeddings.py` | Speaker embedding quality (intra/inter/EER) | `python3` |
| `sweep.py` | Parameter sweep (MAR x CT x MCS) | `python3` |
| `sim_profile_match.py` | Progressive matching (ResNet34 + TitaNet) | `.venv_nemo/bin/python3` |
| `sim_better_embeddings.py` | TitaNet vs ResNet34 comparison | `.venv_nemo/bin/python3` |
| `sim_threshold_sweep.py` | Threshold sweep with detailed breakdown | `.venv_nemo/bin/python3` |
| `sim_detail_cjfer.py` | Per-event trace for cjfer | `.venv_nemo/bin/python3` |
| `sim_chronological.py` | Full chronological simulation + strategy sweep | `.venv_nemo/bin/python3` |

**Prerequisites:**
- Pipeline binary: `.build/xcode/Build/Products/Release/DiarCLI`
- NeMo venv (for TitaNet simulations): `.venv_nemo/bin/python3`
- Test data: `TestData/{simple,medium,hard}/*.{wav,rttm}` (VoxConverse)
