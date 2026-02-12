#!/usr/bin/env python3
"""Evaluate Swift diarization pipeline against VoxConverse ground truth.

Saves results to eval_results/ for comparison across runs.

Usage (from project root):
    python3 eval/eval_swift.py                       # Run all files
    python3 eval/eval_swift.py --category simple     # Quick check (2 files, ~40s)
    python3 eval/eval_swift.py --category medium     # Medium complexity (2 files)
    python3 eval/eval_swift.py --category hard       # Hard files only (3 files)
    python3 eval/eval_swift.py --files akthc,ampme   # Specific file(s) only
    python3 eval/eval_swift.py --save-baseline       # Save results as baseline
"""
import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass

CLI = ".build/xcode/Build/Products/Release/DiarCLI"
SORTFORMER_MODEL = "Models/sortformer_4spk_v21.mlpackage"
EMB_MODEL = "Models/wespeaker_resnet34.mlpackage"
TEST_DATA = Path(__file__).resolve().parent.parent / "TestData"
RESULTS_DIR = Path("eval_results")
BASELINE_FILE = RESULTS_DIR / "baseline.json"
LATEST_FILE = RESULTS_DIR / "latest.json"


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


def load_rttm(rttm_path: Path) -> list[Segment]:
    segments = []
    for line in rttm_path.read_text().strip().split("\n"):
        if not line.startswith("SPEAKER"):
            continue
        parts = line.split()
        start = float(parts[3])
        duration = float(parts[4])
        speaker = parts[7]
        segments.append(Segment(start=start, end=start + duration, speaker=speaker))
    return sorted(segments, key=lambda s: s.start)


def run_swift(wav_path: Path,
              emb_model: str | None = None,
              window_duration: float | None = None,
              min_active_ratio: float | None = None,
              clustering_threshold: float | None = None,
              min_emb_padding: float | None = None,
              min_cluster_size: int | None = None) -> list[Segment]:
    cmd = [CLI, "run", str(wav_path),
           "--sortformer-model", SORTFORMER_MODEL,
           "--emb-model", emb_model or EMB_MODEL]
    if window_duration is not None:
        cmd += ["--window-duration", str(window_duration)]
    if min_active_ratio is not None:
        cmd += ["--min-active-ratio", str(min_active_ratio)]
    if clustering_threshold is not None:
        cmd += ["--clustering-threshold", str(clustering_threshold)]
    if min_emb_padding is not None:
        cmd += ["--min-emb-padding", str(min_emb_padding)]
    if min_cluster_size is not None:
        cmd += ["--min-cluster-size", str(min_cluster_size)]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=600,
    )
    segments = []
    for line in result.stdout.split("\n"):
        m = re.match(r"\s+(SPEAKER_\d+): ([\d.]+)s - ([\d.]+)s", line)
        if m:
            segments.append(Segment(
                start=float(m.group(2)),
                end=float(m.group(3)),
                speaker=m.group(1),
            ))
    return segments


def compute_der(ref_segments: list[Segment], hyp_segments: list[Segment]) -> dict:
    resolution = 0.1
    max_time = max(
        max((s.end for s in ref_segments), default=0),
        max((s.end for s in hyp_segments), default=0),
    )
    num_frames = int(max_time / resolution) + 1

    ref_speakers = [None] * num_frames
    hyp_speakers = [None] * num_frames

    for seg in ref_segments:
        for i in range(int(seg.start / resolution), min(int(seg.end / resolution), num_frames)):
            ref_speakers[i] = seg.speaker

    for seg in hyp_segments:
        for i in range(int(seg.start / resolution), min(int(seg.end / resolution), num_frames)):
            hyp_speakers[i] = seg.speaker

    overlap_matrix = {}
    for r, h in zip(ref_speakers, hyp_speakers):
        if r is not None and h is not None:
            overlap_matrix[(r, h)] = overlap_matrix.get((r, h), 0) + 1

    mapping = {}
    assigned_hyp = set()
    pairs = sorted(overlap_matrix.items(), key=lambda x: -x[1])
    for (ref_spk, hyp_spk), count in pairs:
        if ref_spk not in mapping and hyp_spk not in assigned_hyp:
            mapping[ref_spk] = hyp_spk
            assigned_hyp.add(hyp_spk)

    ref_speech = sum(1 for r in ref_speakers if r is not None)
    missed = 0
    false_alarm = 0
    confusion = 0
    correct = 0

    for r, h in zip(ref_speakers, hyp_speakers):
        if r is not None and h is None:
            missed += 1
        elif r is None and h is not None:
            false_alarm += 1
        elif r is not None and h is not None:
            if mapping.get(r) == h:
                correct += 1
            else:
                confusion += 1

    der = ((missed + false_alarm + confusion) / ref_speech * 100) if ref_speech > 0 else 0
    return {
        "ref_speech_sec": ref_speech * resolution,
        "missed_pct": (missed / ref_speech * 100) if ref_speech > 0 else 0,
        "false_alarm_pct": (false_alarm / ref_speech * 100) if ref_speech > 0 else 0,
        "confusion_pct": (confusion / ref_speech * 100) if ref_speech > 0 else 0,
        "accuracy_pct": (correct / ref_speech * 100) if ref_speech > 0 else 0,
        "der_pct": der,
    }


def save_results(results: list[dict], path: Path, merge: bool = False):
    """Save evaluation results to JSON. If merge=True, update existing file per-file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_files = {}
    if merge and path.exists():
        existing = json.loads(path.read_text())
        existing_files = existing.get("files", {})

    existing_files.update({r["file_id"]: r for r in results})

    all_ders = [f["der_pct"] for f in existing_files.values()]
    payload = {
        "timestamp": datetime.now().isoformat(),
        "mean_der": sum(all_ders) / len(all_ders) if all_ders else 0,
        "files": existing_files,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_results(path: Path) -> dict | None:
    """Load previously saved results."""
    if not path.exists():
        return None
    return json.loads(path.read_text())


def print_comparison(results: list[dict], baseline: dict | None):
    """Print results table with optional baseline comparison."""
    print("\n" + "=" * 100)
    print("SWIFT DIARIZATION PIPELINE vs VOXCONVERSE GROUND TRUTH")
    print("=" * 100)

    has_baseline = baseline is not None
    if has_baseline:
        header = (
            f"{'ID':<8} {'Cat':<7} {'GT':>3} {'Pred':>4} "
            f"{'Missed':>8} {'FA':>8} {'Confus':>8} "
            f"{'DER':>8} {'Baseline':>9} {'Delta':>7} {'Time':>6}"
        )
    else:
        header = (
            f"{'ID':<8} {'Cat':<7} {'GT':>3} {'Pred':>4} "
            f"{'Missed':>8} {'FA':>8} {'Confus':>8} "
            f"{'DER':>8} {'Acc':>8} {'Time':>6}"
        )

    print(f"\n{header}")
    print("-" * 100)

    for r in results:
        fid = r["file_id"]
        base_row = (
            f"{fid:<8} {r['category']:<7} {r['gt_speakers']:>3} {r['hyp_speakers']:>4} "
            f"{r['missed_pct']:>7.1f}% {r['false_alarm_pct']:>7.1f}% "
            f"{r['confusion_pct']:>7.1f}% {r['der_pct']:>7.1f}%"
        )
        if has_baseline and fid in baseline["files"]:
            bl_der = baseline["files"][fid]["der_pct"]
            delta = r["der_pct"] - bl_der
            sign = "+" if delta > 0 else ""
            print(f"{base_row} {bl_der:>8.1f}% {sign}{delta:>6.1f}% {r['time']:>5.1f}s")
        elif has_baseline:
            print(f"{base_row} {'n/a':>9} {'':>7} {r['time']:>5.1f}s")
        else:
            print(f"{base_row} {r['accuracy_pct']:>7.1f}% {r['time']:>5.1f}s")

    n = len(results)
    avg_der = sum(r["der_pct"] for r in results) / n
    correct = sum(1 for r in results if r["hyp_speakers"] == r["gt_speakers"])

    print("-" * 100)
    summary = f"\nMean DER: {avg_der:.1f}%  Speaker count correct: {correct}/{n}"
    if has_baseline:
        bl_ders = [
            baseline["files"][r["file_id"]]["der_pct"]
            for r in results if r["file_id"] in baseline["files"]
        ]
        if bl_ders:
            bl_mean = sum(bl_ders) / len(bl_ders)
            delta = avg_der - bl_mean
            sign = "+" if delta > 0 else ""
            summary += f"  (baseline: {bl_mean:.1f}%, delta: {sign}{delta:.1f}%)"
    print(summary)
    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Swift diarization pipeline")
    parser.add_argument("--category", type=str, default=None,
                        choices=["simple", "medium", "hard"],
                        help="Run only files from this category")
    parser.add_argument("--files", type=str, default=None,
                        help="Comma-separated file IDs (default: all)")
    parser.add_argument("--emb-model", type=str, default=None,
                        help="Path to CoreML embedding model (.mlpackage)")
    parser.add_argument("--window-duration", type=float, default=None,
                        help="Sliding window duration in seconds (default: 30)")
    parser.add_argument("--min-active-ratio", type=float, default=None,
                        help="Min speaker activity ratio (default: 0.2)")
    parser.add_argument("--clustering-threshold", type=float, default=None,
                        help="Clustering cosine distance threshold (default: 0.5)")
    parser.add_argument("--min-emb-padding", type=float, default=None,
                        help="Min embedding audio padding in seconds (default: 0.5)")
    parser.add_argument("--min-cluster-size", type=int, default=None,
                        help="Min embeddings per cluster; smaller absorbed (default: 1)")
    parser.add_argument("--save-baseline", action="store_true",
                        help="Save current results as the baseline for future comparison")
    args = parser.parse_args()

    categories = [args.category] if args.category else ["simple", "medium", "hard"]
    test_files = []
    for category in categories:
        cat_dir = TEST_DATA / category
        if not cat_dir.exists():
            continue
        for wav in sorted(cat_dir.glob("*.wav")):
            rttm = cat_dir / f"{wav.stem}.rttm"
            if rttm.exists():
                test_files.append((wav, rttm, category))

    if args.files:
        file_ids = set(args.files.split(","))
        test_files = [(w, r, c) for w, r, c in test_files if w.stem in file_ids]

    if not test_files:
        print("No test files found")
        sys.exit(1)

    print(f"Evaluating Swift pipeline (Sortformer + CoreML) on {len(test_files)} VoxConverse files\n")

    results = []
    for wav_path, rttm_path, category in test_files:
        print(f"  [{category}] {wav_path.stem}...", end=" ", flush=True)
        t0 = time.time()

        hyp_segments = run_swift(wav_path,
                                  emb_model=args.emb_model,
                                  window_duration=args.window_duration,
                                  min_active_ratio=args.min_active_ratio,
                                  clustering_threshold=args.clustering_threshold,
                                  min_emb_padding=args.min_emb_padding,
                                  min_cluster_size=args.min_cluster_size)
        gt_segments = load_rttm(rttm_path)

        gt_speakers = len(set(s.speaker for s in gt_segments))
        hyp_speakers = len(set(s.speaker for s in hyp_segments))

        metrics = compute_der(gt_segments, hyp_segments)
        elapsed = time.time() - t0

        der = metrics["der_pct"]
        print(f"DER={der:.1f}%  speakers={hyp_speakers}/{gt_speakers}  ({elapsed:.1f}s)")

        results.append({
            "file_id": wav_path.stem,
            "category": category,
            "gt_speakers": gt_speakers,
            "hyp_speakers": hyp_speakers,
            "time": round(elapsed, 1),
            **metrics,
        })

    # Load baseline for comparison
    baseline = load_results(BASELINE_FILE)

    # Print comparison table
    print_comparison(results, baseline)

    # Save results
    save_results(results, LATEST_FILE)
    print(f"\nResults saved to {LATEST_FILE}")

    if args.save_baseline:
        save_results(results, BASELINE_FILE, merge=True)
        print(f"Baseline saved to {BASELINE_FILE}")
    elif baseline is None:
        print("No baseline found. Run with --save-baseline to set one.")


if __name__ == "__main__":
    main()
