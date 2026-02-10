#!/usr/bin/env python3
"""Evaluate NeMo Sortformer diarization on VoxConverse test files.

Establishes the Python reference baseline for CoreML conversion validation.

Usage (from project root):
    # Set up nemo venv first:
    #   python3 -m venv .venv_nemo
    #   .venv_nemo/bin/pip install -r eval/requirements_nemo.txt
    #
    .venv_nemo/bin/python3 eval/eval_sortformer.py               # All files
    .venv_nemo/bin/python3 eval/eval_sortformer.py --files akthc  # Single file
    .venv_nemo/bin/python3 eval/eval_sortformer.py --save-ref     # Save reference tensors
"""
import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

TEST_DATA = Path(__file__).resolve().parent.parent / "TestData"
RESULTS_DIR = Path("eval_results")
SORTFORMER_BASELINE = RESULTS_DIR / "sortformer_baseline.json"
REF_DATA_DIR = Path("eval") / "reference_data"

SAMPLE_RATE = 16000
SIGMOID_THRESHOLD = 0.5
FRAME_DURATION_S = 0.08  # 80ms per Sortformer output frame


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


def load_rttm(rttm_path: Path) -> list[Segment]:
    """Load ground truth RTTM file."""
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


def compute_der(ref_segments: list[Segment], hyp_segments: list[Segment]) -> dict:
    """Frame-level DER computation at 0.1s resolution (matches eval_swift.py)."""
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


def sigmoids_to_segments(
    sigmoids: np.ndarray,
    threshold: float = SIGMOID_THRESHOLD,
) -> list[Segment]:
    """Convert (T, 4) sigmoid output to speaker segments.

    Each column is an independent speaker channel. Active regions above
    threshold become segments. Speaker labels are SPEAKER_00..SPEAKER_03.
    """
    num_frames, num_speakers = sigmoids.shape
    segments = []

    for spk_idx in range(num_speakers):
        activity = sigmoids[:, spk_idx] > threshold
        if not activity.any():
            continue

        in_segment = False
        seg_start = 0
        for t in range(num_frames):
            if activity[t] and not in_segment:
                seg_start = t
                in_segment = True
            elif not activity[t] and in_segment:
                start_s = seg_start * FRAME_DURATION_S
                end_s = t * FRAME_DURATION_S
                segments.append(Segment(
                    start=start_s,
                    end=end_s,
                    speaker=f"SPEAKER_{spk_idx:02d}",
                ))
                in_segment = False
        if in_segment:
            start_s = seg_start * FRAME_DURATION_S
            end_s = num_frames * FRAME_DURATION_S
            segments.append(Segment(
                start=start_s,
                end=end_s,
                speaker=f"SPEAKER_{spk_idx:02d}",
            ))

    return sorted(segments, key=lambda s: s.start)


def get_device() -> torch.device:
    """Get best available device (MPS > CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_sortformer_model():
    """Load Sortformer model from HuggingFace via NeMo."""
    from nemo.collections.asr.models import SortformerEncLabelModel

    device = get_device()
    print(f"Using device: {device}")

    model = SortformerEncLabelModel.from_pretrained("nvidia/diar_sortformer_4spk-v1")
    model.eval()
    model = model.to(device)
    return model


def run_sortformer(model, wav_path: Path) -> tuple[np.ndarray, list[Segment]]:
    """Run Sortformer inference on a single audio file.

    Returns:
        sigmoids: (T, 4) numpy array of speaker probabilities
        segments: list of DiarizationSegment from thresholded output
    """
    audio, sr = sf.read(wav_path, dtype="float32")
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE}Hz, got {sr}Hz: {wav_path}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    device = next(model.parameters()).device
    audio_tensor = torch.tensor(audio).unsqueeze(0).to(device)
    audio_length = torch.tensor([len(audio)]).to(device)

    with torch.no_grad():
        # NeMo normalizes internally: (1 / (max + eps)) * signal
        preds = model.forward(
            audio_signal=audio_tensor,
            audio_signal_length=audio_length,
        )
        # preds shape: (1, T, 4) - sigmoid probabilities
        sigmoids = preds[0].cpu().numpy()

    segments = sigmoids_to_segments(sigmoids)
    return sigmoids, segments


def save_results(results: list[dict], path: Path):
    """Save evaluation results to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    all_ders = [r["der_pct"] for r in results]
    payload = {
        "timestamp": datetime.now().isoformat(),
        "model": "nvidia/diar_sortformer_4spk-v1",
        "mean_der": sum(all_ders) / len(all_ders) if all_ders else 0,
        "files": {r["file_id"]: r for r in results},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def print_results(results: list[dict]):
    """Print results table."""
    print("\n" + "=" * 90)
    print("SORTFORMER (NeMo Python) vs VOXCONVERSE GROUND TRUTH")
    print("=" * 90)

    header = (
        f"{'ID':<8} {'Cat':<7} {'GT':>3} {'Pred':>4} "
        f"{'Missed':>8} {'FA':>8} {'Confus':>8} "
        f"{'DER':>8} {'Time':>6}"
    )
    print(f"\n{header}")
    print("-" * 90)

    for r in results:
        print(
            f"{r['file_id']:<8} {r['category']:<7} "
            f"{r['gt_speakers']:>3} {r['hyp_speakers']:>4} "
            f"{r['missed_pct']:>7.1f}% {r['false_alarm_pct']:>7.1f}% "
            f"{r['confusion_pct']:>7.1f}% {r['der_pct']:>7.1f}% "
            f"{r['time']:>5.1f}s"
        )

    n = len(results)
    avg_der = sum(r["der_pct"] for r in results) / n
    correct = sum(1 for r in results if r["hyp_speakers"] == r["gt_speakers"])
    print("-" * 90)
    print(f"\nMean DER: {avg_der:.1f}%  Speaker count correct: {correct}/{n}")
    print(f"Note: Sortformer max 4 speakers per file (no chunking/clustering)")
    print("=" * 90)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate NeMo Sortformer on VoxConverse"
    )
    parser.add_argument(
        "--files", type=str, default=None,
        help="Comma-separated file IDs (default: all)",
    )
    parser.add_argument(
        "--category", type=str, default=None,
        choices=["simple", "medium", "hard"],
    )
    parser.add_argument(
        "--save-ref", action="store_true",
        help="Save reference sigmoid tensors for CoreML validation",
    )
    args = parser.parse_args()

    # Collect test files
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
        return

    # Load model
    print("Loading Sortformer model from HuggingFace...")
    model = load_sortformer_model()
    print(f"Model loaded. Evaluating on {len(test_files)} files.\n")

    results = []
    for wav_path, rttm_path, category in test_files:
        print(f"  [{category}] {wav_path.stem}...", end=" ", flush=True)
        t0 = time.time()

        sigmoids, hyp_segments = run_sortformer(model, wav_path)
        gt_segments = load_rttm(rttm_path)

        gt_speakers = len(set(s.speaker for s in gt_segments))
        hyp_speakers = len(set(s.speaker for s in hyp_segments))

        metrics = compute_der(gt_segments, hyp_segments)
        elapsed = time.time() - t0

        print(
            f"DER={metrics['der_pct']:.1f}%  "
            f"speakers={hyp_speakers}/{gt_speakers}  "
            f"({elapsed:.1f}s)"
        )

        results.append({
            "file_id": wav_path.stem,
            "category": category,
            "gt_speakers": gt_speakers,
            "hyp_speakers": hyp_speakers,
            "time": round(elapsed, 1),
            **metrics,
        })

        # Save reference tensors for CoreML validation
        if args.save_ref:
            REF_DATA_DIR.mkdir(parents=True, exist_ok=True)
            np.save(
                REF_DATA_DIR / f"{wav_path.stem}_sortformer_sigmoids.npy",
                sigmoids,
            )
            print(f"    -> Saved reference: {sigmoids.shape}")

    print_results(results)

    save_results(results, SORTFORMER_BASELINE)
    print(f"\nResults saved to {SORTFORMER_BASELINE}")


if __name__ == "__main__":
    main()
