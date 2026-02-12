#!/usr/bin/env python3
"""Test if better embeddings would fix profile matching.

Keeps our pipeline's segmentation unchanged. For each predicted speaker,
extracts their audio segments and computes embeddings with NeMo TitaNet-Large.
Then runs the same progressive matching simulation.

Usage:
    .venv_nemo/bin/python3 eval/sim_better_embeddings.py
    .venv_nemo/bin/python3 eval/sim_better_embeddings.py --files cjfer,wewoz
    .venv_nemo/bin/python3 eval/sim_better_embeddings.py --model resnet34  # baseline comparison
"""
import argparse
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

CLI = ".build/xcode/Build/Products/Release/DiarCLI"
SORTFORMER_MODEL = "Models/sortformer_4spk_v21.mlpackage"
EMB_MODEL = "Models/wespeaker_resnet34.mlpackage"
TEST_DATA = Path(__file__).resolve().parent.parent / "TestData"
LAST_RUN = Path(tempfile.gettempdir()) / "diar_last_run.json"
SAMPLE_RATE = 16000


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


@dataclass
class ProfileState:
    gt_speaker: str
    embeddings: list = field(default_factory=list)

    def centroid(self) -> list[float]:
        if not self.embeddings:
            return []
        arr = np.array(self.embeddings)
        mean = arr.mean(axis=0)
        norm = np.linalg.norm(mean)
        if norm > 1e-8:
            mean = mean / norm
        return mean.tolist()


def load_rttm(rttm_path):
    segments = []
    for line in rttm_path.read_text().strip().split("\n"):
        if not line.startswith("SPEAKER"):
            continue
        parts = line.split()
        start = float(parts[3])
        duration = float(parts[4])
        segments.append(Segment(start=start, end=start + duration, speaker=parts[7]))
    return segments


def read_wav(path):
    data = path.read_bytes()
    offset = 12
    while offset < len(data) - 8:
        chunk_id = data[offset:offset + 4]
        chunk_size = struct.unpack('<I', data[offset + 4:offset + 8])[0]
        if chunk_id == b'data':
            audio_data = data[offset + 8:offset + 8 + chunk_size]
            return np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        offset += 8 + chunk_size
        if chunk_size % 2:
            offset += 1
    raise ValueError(f"No data chunk in {path}")


def write_wav(path, samples):
    samples_int = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    audio_bytes = samples_int.tobytes()
    with open(path, 'wb') as f:
        f.write(b'RIFF')
        f.write(struct.pack('<I', 36 + len(audio_bytes)))
        f.write(b'WAVE')
        f.write(b'fmt ')
        f.write(struct.pack('<IHHIIHH', 16, 1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16))
        f.write(b'data')
        f.write(struct.pack('<I', len(audio_bytes)))
        f.write(audio_bytes)


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def map_hyp_to_gt(gt_segments, hyp_segments):
    resolution = 0.1
    max_time = max(
        max((s.end for s in gt_segments), default=0),
        max((s.end for s in hyp_segments), default=0),
    )
    num_frames = int(max_time / resolution) + 1
    ref_speakers = [None] * num_frames
    hyp_speakers = [None] * num_frames
    for seg in gt_segments:
        for i in range(int(seg.start / resolution), min(int(seg.end / resolution), num_frames)):
            ref_speakers[i] = seg.speaker
    for seg in hyp_segments:
        for i in range(int(seg.start / resolution), min(int(seg.end / resolution), num_frames)):
            hyp_speakers[i] = seg.speaker
    per_hyp = {}
    for r, h in zip(ref_speakers, hyp_speakers):
        if r is not None and h is not None:
            per_hyp.setdefault(h, {})
            per_hyp[h][r] = per_hyp[h].get(r, 0) + 1
    best_map = {}
    for hyp_spk, gt_counts in per_hyp.items():
        best_map[hyp_spk] = max(gt_counts, key=gt_counts.get)
    return best_map


# ---- Embedding models ----

_titanet_model = None
_resnet34_pipeline = None


def load_titanet():
    global _titanet_model
    if _titanet_model is None:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
        print("  Loading NeMo TitaNet-Large...", flush=True)
        _titanet_model = EncDecSpeakerLabelModel.from_pretrained(
            "nvidia/speakerverification_en_titanet_large"
        )
        _titanet_model.eval()
    return _titanet_model


def get_titanet_embedding(audio_np):
    """Get TitaNet embedding from raw audio numpy array."""
    model = load_titanet()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        write_wav(Path(f.name), audio_np)
        tmp_path = f.name
    try:
        embs = model.get_embedding(tmp_path)
        return embs.cpu().numpy().flatten()
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def get_resnet34_embedding(audio_np):
    """Get ResNet34 embedding via CLI (current model, for comparison)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        write_wav(Path(f.name), audio_np)
        tmp_path = f.name
    try:
        cmd = [CLI, "embed", tmp_path, "--raw"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        values = [float(x) for x in result.stdout.strip().split()]
        return np.array(values) if len(values) == 256 else None
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def extract_speaker_audio(full_audio, hyp_segments, speaker_label):
    """Concatenate all audio for a predicted speaker, return up to 30s."""
    pieces = []
    total = 0
    max_samples = 30 * SAMPLE_RATE  # cap at 30s
    for seg in sorted(hyp_segments, key=lambda s: s.start):
        if seg.speaker != speaker_label:
            continue
        s = max(0, int(seg.start * SAMPLE_RATE))
        e = min(len(full_audio), int(seg.end * SAMPLE_RATE))
        if e > s:
            chunk = full_audio[s:e]
            pieces.append(chunk)
            total += len(chunk)
            if total >= max_samples:
                break
    if not pieces:
        return None
    audio = np.concatenate(pieces)[:max_samples]
    # Minimum 0.5s
    if len(audio) < SAMPLE_RATE // 2:
        padded = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        padded[:len(audio)] = audio
        audio = padded
    return audio


def run_pipeline(wav_path):
    """Run our pipeline, return segments."""
    cmd = [
        CLI, "run", str(wav_path),
        "--sortformer-model", SORTFORMER_MODEL,
        "--emb-model", EMB_MODEL,
        "--window-duration", "10",
        "--min-active-ratio", "0.05",
        "--clustering-threshold", "0.5",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    hyp_segments = []
    for line in result.stdout.split("\n"):
        m = re.match(r"\s+(SPEAKER_\d+): ([\d.]+)s - ([\d.]+)s", line)
        if m:
            hyp_segments.append(Segment(
                start=float(m.group(2)), end=float(m.group(3)), speaker=m.group(1),
            ))
    # Also load ResNet34 embeddings for comparison
    with open(LAST_RUN) as f:
        last_run = json.load(f)
    r34_embeddings = {s["label"]: s["embedding"] for s in last_run["speakers"]}
    return hyp_segments, r34_embeddings


def compute_new_embeddings(full_audio, hyp_segments, model_name, get_emb_fn):
    """Compute embeddings for each predicted speaker using the given model."""
    speakers = sorted(set(s.speaker for s in hyp_segments))
    embeddings = {}
    for spk in speakers:
        audio = extract_speaker_audio(full_audio, hyp_segments, spk)
        if audio is None:
            continue
        emb = get_emb_fn(audio)
        if emb is not None:
            embeddings[spk] = emb.tolist() if isinstance(emb, np.ndarray) else emb
    return embeddings


def simulate_progressive(hyp_segments, embeddings, best_map, threshold):
    seen_order = []
    seen_set = set()
    for seg in sorted(hyp_segments, key=lambda s: s.start):
        if seg.speaker not in seen_set:
            seen_set.add(seg.speaker)
            seen_order.append(seg.speaker)

    profiles = {}
    events = []
    for hyp_spk in seen_order:
        if hyp_spk not in embeddings:
            continue
        emb = embeddings[hyp_spk]
        actual_gt = best_map.get(hyp_spk)

        best_profile = None
        best_sim = -1.0
        for gt_spk, profile in profiles.items():
            centroid = profile.centroid()
            if not centroid:
                continue
            sim = cosine_similarity(emb, centroid)
            if sim > best_sim:
                best_sim = sim
                best_profile = gt_spk

        if best_profile is not None and best_sim >= threshold:
            correct = (best_profile == actual_gt)
            if correct:
                profiles[best_profile].embeddings.append(emb)
                events.append((hyp_spk, "auto_correct", {
                    "matched_to": best_profile, "actual": actual_gt,
                    "sim": best_sim, "profile_embs": len(profiles[best_profile].embeddings),
                }))
            else:
                if actual_gt:
                    if actual_gt not in profiles:
                        profiles[actual_gt] = ProfileState(gt_speaker=actual_gt)
                    profiles[actual_gt].embeddings.append(emb)
                events.append((hyp_spk, "auto_wrong", {
                    "matched_to": best_profile, "actual": actual_gt, "sim": best_sim,
                }))
        else:
            if actual_gt:
                if actual_gt not in profiles:
                    profiles[actual_gt] = ProfileState(gt_speaker=actual_gt)
                profiles[actual_gt].embeddings.append(emb)
            events.append((hyp_spk, "manual", {
                "actual": actual_gt, "best_sim": best_sim, "best_profile": best_profile,
            }))
    return events, profiles


def analyze_file(wav_path, rttm_path, category, model_name, get_emb_fn, threshold):
    file_id = wav_path.stem
    gt_segments = load_rttm(rttm_path)
    gt_speakers = sorted(set(s.speaker for s in gt_segments))

    print(f"\n{'=' * 80}")
    print(f"{file_id} ({category}) — {len(gt_speakers)} GT speakers")
    print(f"{'=' * 80}")

    # Run pipeline
    print(f"  Running pipeline...", end=" ", flush=True)
    t0 = time.time()
    hyp_segments, r34_embeddings = run_pipeline(wav_path)
    hyp_speakers = sorted(set(s.speaker for s in hyp_segments))
    print(f"{len(hyp_speakers)} predicted ({time.time() - t0:.1f}s)")

    best_map = map_hyp_to_gt(gt_segments, hyp_segments)

    # Compute new embeddings
    full_audio = read_wav(wav_path)
    print(f"  Computing {model_name} embeddings for {len(hyp_speakers)} speakers...",
          end=" ", flush=True)
    t0 = time.time()
    new_embeddings = compute_new_embeddings(full_audio, hyp_segments, model_name, get_emb_fn)
    print(f"done ({time.time() - t0:.1f}s)")

    # Similarity comparison: ResNet34 vs new model
    print(f"\n  Embedding quality comparison:")
    for label, embs, name in [
        ("ResNet34", r34_embeddings, "R34"),
        (model_name, new_embeddings, "NEW"),
    ]:
        intra_sims = []
        inter_sims = []
        spk_list = sorted(embs.keys())
        for i, s1 in enumerate(spk_list):
            gt1 = best_map.get(s1)
            for s2 in spk_list[i + 1:]:
                gt2 = best_map.get(s2)
                sim = cosine_similarity(embs[s1], embs[s2])
                if gt1 and gt2 and gt1 == gt2:
                    intra_sims.append(sim)
                elif gt1 and gt2:
                    inter_sims.append(sim)

        intra = np.array(intra_sims) if intra_sims else np.array([0])
        inter = np.array(inter_sims) if inter_sims else np.array([0])
        gap = intra.mean() - inter.mean()
        print(f"    {name:>4}: intra={intra.mean():.3f}±{intra.std():.3f}  "
              f"inter={inter.mean():.3f}±{inter.std():.3f}  "
              f"gap={gap:.3f}  "
              f"(intra_min={intra.min():.3f}, inter_max={inter.max():.3f})")

    # Run progressive simulation with new embeddings
    events, profiles = simulate_progressive(hyp_segments, new_embeddings, best_map, threshold)

    manual = sum(1 for _, a, _ in events if a == "manual")
    auto_correct = sum(1 for _, a, _ in events if a == "auto_correct")
    auto_wrong = sum(1 for _, a, _ in events if a == "auto_wrong")
    total = len(events)

    print(f"\n  Progressive matching ({model_name}, threshold={threshold}):")
    print(f"    {manual} manual, {auto_correct} auto-correct, {auto_wrong} auto-wrong "
          f"(of {total})")
    if auto_correct + auto_wrong > 0:
        acc = auto_correct / (auto_correct + auto_wrong) * 100
        print(f"    Auto-match accuracy: {acc:.0f}%")
    print(f"    User effort: {manual + auto_wrong} actions")

    # Also run with ResNet34 for comparison
    events_r34, _ = simulate_progressive(hyp_segments, r34_embeddings, best_map, threshold)
    manual_r34 = sum(1 for _, a, _ in events_r34 if a == "manual")
    correct_r34 = sum(1 for _, a, _ in events_r34 if a == "auto_correct")
    wrong_r34 = sum(1 for _, a, _ in events_r34 if a == "auto_wrong")

    print(f"\n  Comparison (ResNet34 baseline, threshold={threshold}):")
    print(f"    {manual_r34} manual, {correct_r34} auto-correct, {wrong_r34} auto-wrong")
    if correct_r34 + wrong_r34 > 0:
        acc_r34 = correct_r34 / (correct_r34 + wrong_r34) * 100
        print(f"    Auto-match accuracy: {acc_r34:.0f}%")
    print(f"    User effort: {manual_r34 + wrong_r34} actions")

    return {
        "file_id": file_id, "category": category,
        "gt_speakers": len(gt_speakers), "hyp_speakers": len(hyp_speakers),
        "new_manual": manual, "new_correct": auto_correct, "new_wrong": auto_wrong,
        "r34_manual": manual_r34, "r34_correct": correct_r34, "r34_wrong": wrong_r34,
        "total": total,
    }


def main():
    parser = argparse.ArgumentParser(description="Test better embeddings for profile matching")
    parser.add_argument("--files", type=str, default=None,
                        help="Comma-separated file IDs (default: all)")
    parser.add_argument("--model", type=str, default="titanet",
                        choices=["titanet", "resnet34"],
                        help="Embedding model to test (default: titanet)")
    parser.add_argument("--threshold", type=float, default=0.25,
                        help="Cosine similarity threshold (default: 0.25)")
    args = parser.parse_args()

    if args.model == "titanet":
        get_emb_fn = get_titanet_embedding
        model_name = "TitaNet-L"
    else:
        get_emb_fn = get_resnet34_embedding
        model_name = "ResNet34"

    file_filter = set(args.files.split(",")) if args.files else None
    test_files = []
    for category in ["simple", "medium", "hard"]:
        cat_dir = TEST_DATA / category
        if not cat_dir.exists():
            continue
        for wav in sorted(cat_dir.glob("*.wav")):
            rttm = cat_dir / f"{wav.stem}.rttm"
            if rttm.exists():
                if file_filter and wav.stem not in file_filter:
                    continue
                test_files.append((wav, rttm, category))

    if not test_files:
        print("No test files found")
        sys.exit(1)

    print(f"Better embedding test: {model_name} vs ResNet34 (baseline)")
    print(f"Files: {len(test_files)}, threshold: {args.threshold}")

    all_results = []
    for wav_path, rttm_path, category in test_files:
        result = analyze_file(
            wav_path, rttm_path, category, model_name, get_emb_fn, args.threshold,
        )
        all_results.append(result)

    # Summary
    print(f"\n{'=' * 80}")
    print(f"SUMMARY: {model_name} vs ResNet34")
    print(f"{'=' * 80}")
    print(f"{'File':<8} {'GT':>3} {'Pred':>4} │ "
          f"{'R34 effort':>10} {'R34 acc':>8} │ "
          f"{'New effort':>10} {'New acc':>8}")
    print("-" * 72)

    for r in all_results:
        r34_auto = r["r34_correct"] + r["r34_wrong"]
        r34_acc = f"{r['r34_correct'] / r34_auto * 100:.0f}%" if r34_auto > 0 else "n/a"
        r34_eff = r["r34_manual"] + r["r34_wrong"]

        new_auto = r["new_correct"] + r["new_wrong"]
        new_acc = f"{r['new_correct'] / new_auto * 100:.0f}%" if new_auto > 0 else "n/a"
        new_eff = r["new_manual"] + r["new_wrong"]

        print(f"{r['file_id']:<8} {r['gt_speakers']:>3} {r['hyp_speakers']:>4} │ "
              f"{r34_eff:>5}/{r['total']:<4} {r34_acc:>8} │ "
              f"{new_eff:>5}/{r['total']:<4} {new_acc:>8}")

    print("-" * 72)
    t_r34_eff = sum(r["r34_manual"] + r["r34_wrong"] for r in all_results)
    t_new_eff = sum(r["new_manual"] + r["new_wrong"] for r in all_results)
    t_total = sum(r["total"] for r in all_results)
    t_r34_c = sum(r["r34_correct"] for r in all_results)
    t_r34_w = sum(r["r34_wrong"] for r in all_results)
    t_new_c = sum(r["new_correct"] for r in all_results)
    t_new_w = sum(r["new_wrong"] for r in all_results)

    r34_a = t_r34_c + t_r34_w
    new_a = t_new_c + t_new_w
    print(f"{'TOTAL':<8} {'':>3} {'':>4} │ "
          f"{t_r34_eff:>5}/{t_total:<4} "
          f"{t_r34_c / r34_a * 100 if r34_a else 0:>7.0f}% │ "
          f"{t_new_eff:>5}/{t_total:<4} "
          f"{t_new_c / new_a * 100 if new_a else 0:>7.0f}%")

    improvement = t_r34_eff - t_new_eff
    print(f"\nUser effort reduction: {improvement} fewer actions "
          f"({t_r34_eff} → {t_new_eff})")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
