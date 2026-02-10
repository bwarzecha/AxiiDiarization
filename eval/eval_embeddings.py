#!/usr/bin/env python3
"""Evaluate speaker embedding stability: intra-speaker vs inter-speaker similarity.

Uses ground truth RTTM to extract per-speaker audio, splits into 3s chunks,
computes embeddings via CLI, and measures cosine similarity distributions.

Metrics:
  - Intra-speaker similarity: same speaker, different chunks (want > 0.8)
  - Inter-speaker similarity: different speakers (want < 0.5)
  - Cross-session: first-half vs second-half of same speaker (simulates across recordings)

Usage (from project root):
    python3 eval/eval_embeddings.py
    python3 eval/eval_embeddings.py --files akthc,ampme
    python3 eval/eval_embeddings.py --emb-model Models/wespeaker_resnet34.mlpackage
"""
import argparse
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLI = ".build/xcode/Build/Products/Release/DiarCLI"
EMB_WEIGHTS = "Models/wespeaker_resnet34.safetensors"
TEST_DATA = Path(__file__).resolve().parent.parent / "TestData"

SAMPLE_RATE = 16000
CHUNK_DURATION = 3.0  # seconds per embedding chunk
MIN_CHUNK_DURATION = 1.0  # discard chunks shorter than this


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
    return segments


def read_wav(path: Path) -> np.ndarray:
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


def write_wav(path: Path, samples: np.ndarray):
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


def extract_speaker_audio(audio: np.ndarray, segments: list[Segment],
                          speaker: str) -> np.ndarray:
    """Concatenate all audio regions where this speaker is active."""
    pieces = []
    for seg in segments:
        if seg.speaker != speaker:
            continue
        start_sample = int(seg.start * SAMPLE_RATE)
        end_sample = int(seg.end * SAMPLE_RATE)
        start_sample = max(0, min(start_sample, len(audio)))
        end_sample = max(0, min(end_sample, len(audio)))
        if end_sample > start_sample:
            pieces.append(audio[start_sample:end_sample])
    return np.concatenate(pieces) if pieces else np.array([], dtype=np.float32)


def split_into_chunks(audio: np.ndarray) -> list[np.ndarray]:
    """Split audio into fixed-duration chunks."""
    chunk_samples = int(CHUNK_DURATION * SAMPLE_RATE)
    min_samples = int(MIN_CHUNK_DURATION * SAMPLE_RATE)
    chunks = []
    offset = 0
    while offset < len(audio):
        remaining = len(audio) - offset
        if remaining < min_samples:
            break
        end = min(offset + chunk_samples, len(audio))
        chunks.append(audio[offset:end])
        offset += chunk_samples
    return chunks


def get_embedding(wav_path: str, emb_model: str | None = None) -> np.ndarray | None:
    """Run CLI embed --raw and parse the full 256-dim embedding."""
    cmd = [CLI, "embed", wav_path, "--raw"]
    if emb_model:
        cmd += ["--emb-model", emb_model]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

    # --raw outputs a single line of space-separated floats
    output = result.stdout.strip()
    if not output:
        return None
    try:
        values = [float(x) for x in output.split()]
    except ValueError:
        return None

    if len(values) != 256:
        return None

    return np.array(values)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def compute_eer(positive_scores: list[float],
                negative_scores: list[float]) -> tuple[float, float]:
    """Compute Equal Error Rate by sweeping cosine similarity threshold.

    Returns (eer, threshold).
    """
    all_scores = sorted(set(positive_scores + negative_scores))
    pos = np.array(positive_scores)
    neg = np.array(negative_scores)

    best_diff = float('inf')
    best_eer = 1.0
    best_thresh = 0.0

    for thresh in all_scores:
        frr = np.mean(pos < thresh)
        far = np.mean(neg >= thresh)

        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best_eer = (far + frr) / 2
            best_thresh = thresh

    return float(best_eer), float(best_thresh)


def main():
    parser = argparse.ArgumentParser(description="Evaluate embedding stability")
    parser.add_argument("--files", type=str, default=None,
                        help="Comma-separated file IDs (default: all)")
    parser.add_argument("--emb-model", type=str, default=None,
                        help="Path to CoreML embedding model (.mlpackage)")
    args = parser.parse_args()

    # Collect ALL test files by default
    categories = ["simple", "medium", "hard"]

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

    print(f"Evaluating embedding quality on {len(test_files)} files")
    print(f"Chunk duration: {CHUNK_DURATION}s, min chunk: {MIN_CHUNK_DURATION}s")
    if args.emb_model:
        print(f"Using CoreML embedding model: {args.emb_model}")
    else:
        print(f"Using MLX embedding model: {EMB_WEIGHTS}")
    print()

    # Collect all embeddings with speaker labels: (file_id, speaker, embedding)
    all_embeddings: list[tuple[str, str, np.ndarray]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for wav_path, rttm_path, category in test_files:
            audio = read_wav(wav_path)
            segments = load_rttm(rttm_path)
            speakers = sorted(set(s.speaker for s in segments))
            file_id = wav_path.stem

            print(f"[{category}] {file_id}: {len(speakers)} speakers, "
                  f"{len(audio) / SAMPLE_RATE:.1f}s")

            for spk in speakers:
                spk_audio = extract_speaker_audio(audio, segments, spk)
                if len(spk_audio) < MIN_CHUNK_DURATION * SAMPLE_RATE:
                    continue

                chunks = split_into_chunks(spk_audio)
                if not chunks:
                    continue

                spk_label = f"{file_id}_{spk}"
                emb_count = 0
                for ci, chunk in enumerate(chunks):
                    chunk_path = Path(tmpdir) / f"{spk_label}_{ci}.wav"
                    write_wav(chunk_path, chunk)
                    emb = get_embedding(str(chunk_path), emb_model=args.emb_model)
                    if emb is not None:
                        all_embeddings.append((file_id, spk_label, emb))
                        emb_count += 1

                dur = len(spk_audio) / SAMPLE_RATE
                print(f"  {spk}: {dur:.1f}s -> {len(chunks)} chunks, {emb_count} embeddings")

            print()

    # Build all pairwise scores
    print("Computing pairwise similarities...")
    positive_scores = []  # same speaker
    negative_scores = []  # different speakers

    n = len(all_embeddings)
    for i in range(n):
        for j in range(i + 1, n):
            sim = cosine_similarity(all_embeddings[i][2], all_embeddings[j][2])
            if all_embeddings[i][1] == all_embeddings[j][1]:
                positive_scores.append(sim)
            else:
                negative_scores.append(sim)

    print(f"  Positive pairs (same speaker): {len(positive_scores)}")
    print(f"  Negative pairs (diff speaker): {len(negative_scores)}")

    # Compute EER
    eer, thresh = compute_eer(positive_scores, negative_scores)

    # Summary statistics
    pos = np.array(positive_scores)
    neg = np.array(negative_scores)

    # Cross-session: per-speaker first-half vs second-half centroids
    speaker_embs: dict[str, list[np.ndarray]] = {}
    for _, spk_label, emb in all_embeddings:
        speaker_embs.setdefault(spk_label, []).append(emb)

    cross_sims = []
    for spk, embs in speaker_embs.items():
        if len(embs) < 4:
            continue
        mid = len(embs) // 2
        first_half = np.mean(embs[:mid], axis=0)
        second_half = np.mean(embs[mid:], axis=0)
        cross_sims.append(cosine_similarity(first_half, second_half))

    print()
    print("=" * 70)
    print("SPEAKER VERIFICATION EVALUATION")
    print("=" * 70)

    print(f"\nEER (Equal Error Rate): {eer * 100:.2f}%  at threshold {thresh:.4f}")
    print("  Published WeSpeaker ResNet34 on VoxCeleb1: ~1.5% EER")
    print("  Our test data is harder (meeting audio, crosstalk, reverb)")

    print(f"\nPositive pairs (same speaker, {len(positive_scores)} pairs):")
    print(f"  Mean: {pos.mean():.4f}  Std: {pos.std():.4f}")
    print(f"  Min:  {pos.min():.4f}  P5:  {np.percentile(pos, 5):.4f}  "
          f"P25: {np.percentile(pos, 25):.4f}")

    print(f"\nNegative pairs (diff speaker, {len(negative_scores)} pairs):")
    print(f"  Mean: {neg.mean():.4f}  Std: {neg.std():.4f}")
    print(f"  Max:  {neg.max():.4f}  P95: {np.percentile(neg, 95):.4f}  "
          f"P75: {np.percentile(neg, 75):.4f}")

    gap = pos.mean() - neg.mean()
    print(f"\nSeparation gap: {gap:.4f}  (positive mean - negative mean)")

    # At the EER threshold, show error breakdown
    at_thresh_fa = np.mean(neg >= thresh) * 100
    at_thresh_fr = np.mean(pos < thresh) * 100
    print(f"\nAt threshold {thresh:.4f}:")
    print(f"  False Accept Rate:  {at_thresh_fa:.2f}%")
    print(f"  False Reject Rate:  {at_thresh_fr:.2f}%")

    if cross_sims:
        cs = np.array(cross_sims)
        print(f"\nCross-session (first-half vs second-half centroids, {len(cross_sims)} speakers):")
        print(f"  Mean: {cs.mean():.4f}  Min: {cs.min():.4f}  Max: {cs.max():.4f}")

    # Verdict
    print()
    if eer < 0.05:
        print("VERDICT: Good — EER < 5%, model is suitable for speaker fingerprinting")
    elif eer < 0.10:
        print("VERDICT: Marginal — EER 5-10%, may work with enough audio per speaker")
    else:
        print("VERDICT: Poor — EER > 10%, consider a better embedding model")
    print("=" * 70)


if __name__ == "__main__":
    main()
