#!/usr/bin/env python3
"""Parameter sweep for diarization pipeline tuning.

Tests combinations of minActiveRatio, clusteringThreshold, and minClusterSize
against VoxConverse ground truth. Prints results sorted by mean DER.

Usage:
    .venv/bin/python3 eval/sweep.py
    .venv/bin/python3 eval/sweep.py --quick          # fewer combos
    .venv/bin/python3 eval/sweep.py --jobs 4          # parallel workers
    .venv/bin/python3 eval/sweep.py --files akthc,afjiv  # subset of files
"""
import argparse
import itertools
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

CLI = ".build/xcode/Build/Products/Release/DiarCLI"
SORTFORMER_MODEL = "Models/sortformer_4spk_v21.mlpackage"
EMB_MODEL = "Models/wespeaker_resnet34.mlpackage"
TEST_DATA = Path(__file__).resolve().parent.parent / "TestData"

FULL_GRID = {
    "min_active_ratio": [0.01, 0.05, 0.1, 0.2],
    "clustering_threshold": [0.4, 0.45, 0.5],
    "min_cluster_size": [1, 2, 3, 4],
}

QUICK_GRID = {
    "min_active_ratio": [0.05, 0.1],
    "clustering_threshold": [0.45, 0.5],
    "min_cluster_size": [1, 2, 3],
}


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


def find_test_files(file_filter: set[str] | None = None):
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
    return test_files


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


def compute_der(ref_segments: list[Segment], hyp_segments: list[Segment]):
    resolution = 0.1
    max_time = max(
        max((s.end for s in ref_segments), default=0),
        max((s.end for s in hyp_segments), default=0),
    )
    num_frames = int(max_time / resolution) + 1
    ref_speakers = [None] * num_frames
    hyp_speakers = [None] * num_frames

    for seg in ref_segments:
        for i in range(int(seg.start / resolution),
                       min(int(seg.end / resolution), num_frames)):
            ref_speakers[i] = seg.speaker
    for seg in hyp_segments:
        for i in range(int(seg.start / resolution),
                       min(int(seg.end / resolution), num_frames)):
            hyp_speakers[i] = seg.speaker

    overlap_matrix = {}
    for r, h in zip(ref_speakers, hyp_speakers):
        if r is not None and h is not None:
            overlap_matrix[(r, h)] = overlap_matrix.get((r, h), 0) + 1

    mapping = {}
    assigned_hyp = set()
    for (ref_spk, hyp_spk), count in sorted(
        overlap_matrix.items(), key=lambda x: -x[1]
    ):
        if ref_spk not in mapping and hyp_spk not in assigned_hyp:
            mapping[ref_spk] = hyp_spk
            assigned_hyp.add(hyp_spk)

    ref_speech = sum(1 for r in ref_speakers if r is not None)
    missed = fa = confusion = 0
    for r, h in zip(ref_speakers, hyp_speakers):
        if r is not None and h is None:
            missed += 1
        elif r is None and h is not None:
            fa += 1
        elif r is not None and h is not None:
            if mapping.get(r) != h:
                confusion += 1

    der = ((missed + fa + confusion) / ref_speech * 100) if ref_speech else 0
    return der, len(set(s.speaker for s in ref_segments)), \
        len(set(s.speaker for s in hyp_segments))


def run_one_file(wav_path, rttm_path, window_duration,
                 min_active_ratio, clustering_threshold, min_cluster_size):
    cmd = [
        CLI, "run", str(wav_path),
        "--sortformer-model", SORTFORMER_MODEL,
        "--emb-model", EMB_MODEL,
        "--window-duration", str(window_duration),
        "--min-active-ratio", str(min_active_ratio),
        "--clustering-threshold", str(clustering_threshold),
        "--min-cluster-size", str(min_cluster_size),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    hyp = []
    for line in result.stdout.split("\n"):
        m = re.match(r"\s+(SPEAKER_\d+): ([\d.]+)s - ([\d.]+)s", line)
        if m:
            hyp.append(Segment(
                start=float(m.group(2)), end=float(m.group(3)),
                speaker=m.group(1),
            ))
    ref = load_rttm(rttm_path)
    return compute_der(ref, hyp)


def run_combo(combo, test_files, window_duration):
    mar, ct, mcs = combo
    ders = []
    spk_diffs = []
    for wav_path, rttm_path, _ in test_files:
        der, gt_spk, hyp_spk = run_one_file(
            wav_path, rttm_path, window_duration, mar, ct, mcs,
        )
        ders.append(der)
        spk_diffs.append(hyp_spk - gt_spk)
    mean_der = sum(ders) / len(ders)
    return {
        "min_active_ratio": mar,
        "clustering_threshold": ct,
        "min_cluster_size": mcs,
        "mean_der": mean_der,
        "ders": ders,
        "spk_diffs": spk_diffs,
    }


def main():
    parser = argparse.ArgumentParser(description="Parameter sweep")
    parser.add_argument(
        "--quick", action="store_true",
        help="Use smaller parameter grid",
    )
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="Parallel workers (default: 1)",
    )
    parser.add_argument(
        "--window-duration", type=float, default=10.0,
        help="Window duration in seconds (default: 10)",
    )
    parser.add_argument(
        "--files", type=str, default=None,
        help="Comma-separated file IDs (default: all)",
    )
    args = parser.parse_args()

    grid = QUICK_GRID if args.quick else FULL_GRID
    file_filter = set(args.files.split(",")) if args.files else None
    test_files = find_test_files(file_filter)
    if not test_files:
        print("No test files found")
        sys.exit(1)

    combos = list(itertools.product(
        grid["min_active_ratio"],
        grid["clustering_threshold"],
        grid["min_cluster_size"],
    ))
    file_names = [w.stem for w, _, _ in test_files]
    n_runs = len(combos) * len(test_files)

    print(f"Sweep: {len(combos)} combos x {len(test_files)} files"
          f" = {n_runs} runs (jobs={args.jobs})")
    print(f"Files: {', '.join(file_names)}")
    print(f"Grid: {grid}\n")

    t0 = time.time()
    results = []

    if args.jobs <= 1:
        for i, combo in enumerate(combos):
            mar, ct, mcs = combo
            print(
                f"  [{i+1}/{len(combos)}] "
                f"mar={mar} ct={ct} mcs={mcs}...",
                end=" ", flush=True,
            )
            r = run_combo(combo, test_files, args.window_duration)
            results.append(r)
            print(f"DER={r['mean_der']:.1f}%")
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {
                pool.submit(
                    run_combo, combo, test_files, args.window_duration,
                ): combo
                for combo in combos
            }
            done = 0
            for future in as_completed(futures):
                done += 1
                combo = futures[future]
                r = future.result()
                results.append(r)
                mar, ct, mcs = combo
                print(
                    f"  [{done}/{len(combos)}] "
                    f"mar={mar} ct={ct} mcs={mcs} "
                    f"-> DER={r['mean_der']:.1f}%"
                )

    elapsed = time.time() - t0
    results.sort(key=lambda r: r["mean_der"])

    # Print results table
    print(f"\n{'=' * 95}")
    print("PARAMETER SWEEP RESULTS (sorted by mean DER)")
    print(f"{'=' * 95}")

    header = (
        f"{'Rank':>4}  {'MAR':>5}  {'CT':>5}  {'MCS':>4}  "
        f"{'Mean DER':>9}  {'Spk D':>6}  "
        + "  ".join(f"{n:>6}" for n in file_names)
    )
    print(f"\n{header}")
    print("-" * 95)

    for rank, r in enumerate(results[:20], 1):
        spk_mean = sum(r["spk_diffs"]) / len(r["spk_diffs"])
        per_file = "  ".join(f"{d:>5.1f}%" for d in r["ders"])
        print(
            f"{rank:>4}  "
            f"{r['min_active_ratio']:>5.2f}  "
            f"{r['clustering_threshold']:>5.2f}  "
            f"{r['min_cluster_size']:>4}  "
            f"{r['mean_der']:>8.1f}%  "
            f"{spk_mean:>+5.1f}  "
            f"{per_file}"
        )

    print("-" * 95)
    best = results[0]
    print(
        f"\nBest: MAR={best['min_active_ratio']} "
        f"CT={best['clustering_threshold']} "
        f"MCS={best['min_cluster_size']} "
        f"-> {best['mean_der']:.1f}% mean DER"
    )
    print(f"Completed in {elapsed:.0f}s ({n_runs} CLI runs)")
    print(f"{'=' * 95}")


if __name__ == "__main__":
    main()
