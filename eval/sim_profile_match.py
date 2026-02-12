#!/usr/bin/env python3
"""Simulate progressive profile matching during a call.

Models the real user flow:
1. Pipeline produces segments with speaker labels (may over-count)
2. User encounters speakers chronologically (order of first appearance)
3. For each new speaker: try auto-match against existing profiles
4. If no match: user manually labels → embedding added to profile
5. Profiles accumulate embeddings, improving future matching

Tracks: how many manual labels needed, auto-match accuracy.

Usage:
    .venv/bin/python3 eval/sim_profile_match.py
    .venv/bin/python3 eval/sim_profile_match.py --files cjfer,wewoz
    .venv/bin/python3 eval/sim_profile_match.py --threshold 0.3
"""
import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

CLI = ".build/xcode/Build/Products/Release/DiarCLI"
SORTFORMER_MODEL = "Models/sortformer_4spk_v21.mlpackage"
EMB_MODEL = "Models/wespeaker_resnet34.mlpackage"
TEST_DATA = Path(__file__).resolve().parent.parent / "TestData"
LAST_RUN = Path(tempfile.gettempdir()) / "diar_last_run.json"


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


@dataclass
class ProfileState:
    """A profile that accumulates embeddings over time."""
    gt_speaker: str
    embeddings: list = field(default_factory=list)

    def centroid(self) -> list[float]:
        if not self.embeddings:
            return []
        dim = len(self.embeddings[0])
        mean = [0.0] * dim
        for emb in self.embeddings:
            for d in range(dim):
                mean[d] += emb[d]
        scale = 1.0 / len(self.embeddings)
        for d in range(dim):
            mean[d] *= scale
        # L2-normalize
        norm = math.sqrt(sum(x * x for x in mean))
        if norm > 1e-8:
            mean = [x / norm for x in mean]
        return mean


def load_rttm(rttm_path: Path) -> list[Segment]:
    segments = []
    for line in rttm_path.read_text().strip().split("\n"):
        if not line.startswith("SPEAKER"):
            continue
        parts = line.split()
        start = float(parts[3])
        duration = float(parts[4])
        segments.append(Segment(
            start=start, end=start + duration, speaker=parts[7],
        ))
    return segments


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return dot / (norm_a * norm_b)


def map_hyp_to_gt(gt_segments, hyp_segments):
    """Map each predicted speaker to its best GT speaker via frame overlap."""
    resolution = 0.1
    max_time = max(
        max((s.end for s in gt_segments), default=0),
        max((s.end for s in hyp_segments), default=0),
    )
    num_frames = int(max_time / resolution) + 1
    ref_speakers = [None] * num_frames
    hyp_speakers = [None] * num_frames

    for seg in gt_segments:
        for i in range(int(seg.start / resolution),
                       min(int(seg.end / resolution), num_frames)):
            ref_speakers[i] = seg.speaker
    for seg in hyp_segments:
        for i in range(int(seg.start / resolution),
                       min(int(seg.end / resolution), num_frames)):
            hyp_speakers[i] = seg.speaker

    # Per-speaker overlap: hyp_spk -> {gt_spk: frame_count}
    per_hyp = {}
    for r, h in zip(ref_speakers, hyp_speakers):
        if r is not None and h is not None:
            per_hyp.setdefault(h, {})
            per_hyp[h][r] = per_hyp[h].get(r, 0) + 1

    # Each predicted speaker maps to its highest-overlap GT speaker
    best_map = {}
    for hyp_spk, gt_counts in per_hyp.items():
        best_gt = max(gt_counts, key=gt_counts.get)
        best_map[hyp_spk] = best_gt

    return best_map


def run_pipeline(wav_path):
    """Run CLI and return (hyp_segments, speaker_embeddings)."""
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
                start=float(m.group(2)), end=float(m.group(3)),
                speaker=m.group(1),
            ))

    with open(LAST_RUN) as f:
        last_run = json.load(f)
    embeddings = {
        s["label"]: s["embedding"] for s in last_run["speakers"]
    }

    return hyp_segments, embeddings


def simulate_progressive(hyp_segments, embeddings, best_map, threshold):
    """Simulate user progressively labeling speakers.

    Returns list of events: (speaker, action, details)
    action is 'manual' or 'auto_correct' or 'auto_wrong'
    """
    # Order of first appearance in segments
    seen_order = []
    seen_set = set()
    for seg in sorted(hyp_segments, key=lambda s: s.start):
        if seg.speaker not in seen_set:
            seen_set.add(seg.speaker)
            seen_order.append(seg.speaker)

    # Profiles: gt_speaker -> ProfileState
    profiles = {}
    events = []

    for hyp_spk in seen_order:
        if hyp_spk not in embeddings:
            continue

        emb = embeddings[hyp_spk]
        actual_gt = best_map.get(hyp_spk)

        # Try auto-match against existing profiles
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
            # Auto-matched
            correct = (best_profile == actual_gt)
            if correct:
                # Add embedding to profile (strengthens it)
                profiles[best_profile].embeddings.append(emb)
                events.append((hyp_spk, "auto_correct", {
                    "matched_to": best_profile,
                    "actual": actual_gt,
                    "sim": best_sim,
                    "profile_embs": len(profiles[best_profile].embeddings),
                }))
            else:
                # Wrong auto-match — user would correct this
                # Still add to correct profile (user fixes it)
                if actual_gt:
                    if actual_gt not in profiles:
                        profiles[actual_gt] = ProfileState(gt_speaker=actual_gt)
                    profiles[actual_gt].embeddings.append(emb)
                events.append((hyp_spk, "auto_wrong", {
                    "matched_to": best_profile,
                    "actual": actual_gt,
                    "sim": best_sim,
                }))
        else:
            # No match — user manually labels
            if actual_gt:
                if actual_gt not in profiles:
                    profiles[actual_gt] = ProfileState(gt_speaker=actual_gt)
                profiles[actual_gt].embeddings.append(emb)
            events.append((hyp_spk, "manual", {
                "actual": actual_gt,
                "best_sim": best_sim,
                "best_profile": best_profile,
            }))

    return events, profiles


def analyze_file(wav_path, rttm_path, category, threshold):
    """Analyze one file with progressive labeling simulation."""
    file_id = wav_path.stem
    gt_segments = load_rttm(rttm_path)
    gt_speakers = sorted(set(s.speaker for s in gt_segments))

    t0 = time.time()
    hyp_segments, embeddings = run_pipeline(wav_path)
    elapsed = time.time() - t0

    hyp_speakers = sorted(set(s.speaker for s in hyp_segments))
    best_map = map_hyp_to_gt(gt_segments, hyp_segments)

    events, profiles = simulate_progressive(
        hyp_segments, embeddings, best_map, threshold,
    )

    manual_count = sum(1 for _, a, _ in events if a == "manual")
    auto_correct = sum(1 for _, a, _ in events if a == "auto_correct")
    auto_wrong = sum(1 for _, a, _ in events if a == "auto_wrong")
    total = len(events)

    print(f"\n{'=' * 80}")
    print(f"{file_id} ({category}) — {len(gt_speakers)} GT, "
          f"{len(hyp_speakers)} predicted ({elapsed:.1f}s)")
    print(f"{'=' * 80}")

    print(f"\nProgressive labeling (threshold={threshold}):")
    print(f"  Speaker order of appearance:")

    for hyp_spk, action, details in events:
        if action == "manual":
            gt = details["actual"] or "?"
            best_sim = details["best_sim"]
            best_p = details["best_profile"]
            if best_p:
                print(f"  {hyp_spk} [{gt}] → MANUAL "
                      f"(closest: {best_p} sim={best_sim:.3f})")
            else:
                print(f"  {hyp_spk} [{gt}] → MANUAL (first speaker)")
        elif action == "auto_correct":
            gt = details["actual"] or "?"
            matched = details["matched_to"]
            sim = details["sim"]
            n_emb = details["profile_embs"]
            print(f"  {hyp_spk} [{gt}] → AUTO ✓ {matched} "
                  f"(sim={sim:.3f}, profile now has {n_emb} embs)")
        elif action == "auto_wrong":
            actual = details["actual"] or "?"
            matched = details["matched_to"]
            sim = details["sim"]
            print(f"  {hyp_spk} [{actual}] → AUTO ✗ matched {matched} "
                  f"(sim={sim:.3f}) — user corrects")

    print(f"\n  Result: {manual_count} manual, "
          f"{auto_correct} auto-correct, {auto_wrong} auto-wrong "
          f"(of {total} speakers)")
    if total > 0:
        auto_rate = (auto_correct + auto_wrong) / total * 100
        accuracy = auto_correct / (auto_correct + auto_wrong) * 100 \
            if (auto_correct + auto_wrong) > 0 else 0
        print(f"  Auto-match rate: {auto_rate:.0f}% "
              f"({auto_correct + auto_wrong}/{total})")
        if auto_correct + auto_wrong > 0:
            print(f"  Auto-match accuracy: {accuracy:.0f}% "
                  f"({auto_correct}/{auto_correct + auto_wrong})")
        print(f"  User effort: {manual_count + auto_wrong} actions "
              f"({manual_count} label + {auto_wrong} correct)")

    # Profile quality at end
    print(f"\n  Final profiles ({len(profiles)}):")
    for gt_spk in sorted(profiles):
        p = profiles[gt_spk]
        print(f"    {gt_spk}: {len(p.embeddings)} embeddings")

    return {
        "file_id": file_id,
        "category": category,
        "gt_speakers": len(gt_speakers),
        "hyp_speakers": len(hyp_speakers),
        "manual": manual_count,
        "auto_correct": auto_correct,
        "auto_wrong": auto_wrong,
        "total_speakers": total,
        "user_effort": manual_count + auto_wrong,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Simulate progressive profile matching",
    )
    parser.add_argument(
        "--files", type=str, default=None,
        help="Comma-separated file IDs (default: all)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.25,
        help="Cosine similarity threshold for auto-match (default: 0.25)",
    )
    args = parser.parse_args()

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

    print(f"Progressive profile matching simulation: {len(test_files)} files")
    print(f"Config: MAR=0.05, CT=0.5, window=10s")
    print(f"Auto-match threshold: {args.threshold}")

    all_results = []
    for wav_path, rttm_path, category in test_files:
        result = analyze_file(wav_path, rttm_path, category, args.threshold)
        all_results.append(result)

    # Summary
    print(f"\n{'=' * 80}")
    print("OVERALL SUMMARY")
    print(f"{'=' * 80}")
    print(f"{'File':<8} {'GT':>3} {'Pred':>4} {'Manual':>7} "
          f"{'Auto OK':>8} {'Auto Bad':>9} {'User Effort':>12}")
    print("-" * 65)

    t_manual = t_correct = t_wrong = t_total = 0
    for r in all_results:
        effort = r["user_effort"]
        gt = r["gt_speakers"]
        print(f"{r['file_id']:<8} {gt:>3} {r['hyp_speakers']:>4} "
              f"{r['manual']:>7} {r['auto_correct']:>8} "
              f"{r['auto_wrong']:>9} "
              f"{effort:>7} ({effort}/{r['total_speakers']})")
        t_manual += r["manual"]
        t_correct += r["auto_correct"]
        t_wrong += r["auto_wrong"]
        t_total += r["total_speakers"]

    print("-" * 65)
    t_effort = t_manual + t_wrong
    print(f"{'TOTAL':<8} {'':>3} {'':>4} {t_manual:>7} "
          f"{t_correct:>8} {t_wrong:>9} "
          f"{t_effort:>7} ({t_effort}/{t_total})")

    if t_total > 0:
        auto_attempts = t_correct + t_wrong
        print(f"\nAuto-match attempts: {auto_attempts}/{t_total} "
              f"({auto_attempts / t_total * 100:.0f}%)")
        if auto_attempts > 0:
            print(f"Auto-match accuracy: {t_correct}/{auto_attempts} "
                  f"({t_correct / auto_attempts * 100:.0f}%)")
        print(f"Total user effort: {t_effort} actions "
              f"({t_manual} label + {t_wrong} correct mistakes)")
        print(f"Effort vs GT speakers: {t_effort} actions for "
              f"{sum(r['gt_speakers'] for r in all_results)} GT speakers "
              f"across {len(all_results)} files")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
