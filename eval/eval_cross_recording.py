#!/usr/bin/env python3
"""Cross-recording speaker identification evaluation using AMI Meeting Corpus.

AMI has groups of 4 meetings with the same participants. A/B/C/D labels
can swap between meetings (e.g., ES2002d has C/D swapped), so this script
loads the actual participant IDs (global_name) from meetings.xml to get
correct cross-session ground truth.

Metrics:
  - Cross-recording EER: can we tell if two chunks from different recordings
    are the same speaker?
  - Identification accuracy: given a speaker profile from meeting 1,
    correctly identify the same speaker in meeting 2/3/4
  - Profile stability: how consistent are averaged embeddings across sessions

Usage (from project root):
    python3 eval/eval_cross_recording.py
    python3 eval/eval_cross_recording.py --groups ES2002,IS1000
    python3 eval/eval_cross_recording.py --emb-model Models/wespeaker_resnet34.mlpackage
"""
import argparse
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLI = ".build/xcode/Build/Products/Release/DiarCLI"
EMB_WEIGHTS = "Models/wespeaker_resnet34.safetensors"
AMI_ROOT = Path("/Volumes/zimnysezam/diarization-model-data/raw/ami")
SEGMENTS_DIR = AMI_ROOT / "annotations" / "ami_public_manual_1" / "segments"
MEETINGS_XML = (AMI_ROOT / "annotations" / "ami_public_manual_1"
                / "corpusResources" / "meetings.xml")

SAMPLE_RATE = 16000
CHUNK_DURATION = 3.0
MIN_CHUNK_DURATION = 1.0
MIN_SPEAKER_DURATION = 10.0  # need at least 10s per speaker per meeting
MAX_CHUNKS_PER_SPEAKER = 10  # cap to keep evaluation fast


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


def load_speaker_identities() -> dict[str, dict[str, str]]:
    """Load actual participant IDs from meetings.xml.

    Returns {meeting_id: {agent_label: global_name}}, e.g.:
    {"ES2002a": {"A": "MEE006", "B": "FEE005", "C": "MEE007", "D": "MEE008"},
     "ES2002d": {"A": "MEE006", "B": "FEE005", "C": "MEE008", "D": "MEE007"}}

    A/B/C/D labels can swap between meetings in the same group — the
    global_name is the real person identity.
    """
    tree = ET.parse(MEETINGS_XML)
    root = tree.getroot()
    identities: dict[str, dict[str, str]] = {}
    for meeting in root.iter("meeting"):
        obs = meeting.get("observation")
        if obs is None:
            obs_attr = meeting.get(
                "{http://nite.sourceforge.net/}id", ""
            )
            continue
        mapping = {}
        for speaker in meeting.iter("speaker"):
            agent = speaker.get("nxt_agent")
            global_name = speaker.get("global_name")
            if agent and global_name:
                mapping[agent] = global_name
        if mapping:
            identities[obs] = mapping
    return identities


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


def load_ami_segments(meeting_id: str) -> list[Segment]:
    """Load speaker segments from AMI XML annotations."""
    segments = []
    for xml_path in sorted(SEGMENTS_DIR.glob(f"{meeting_id}.*.segments.xml")):
        # Extract speaker label (A, B, C, D) from filename
        parts = xml_path.stem.split(".")
        speaker = parts[1]  # e.g., "A" from "ES2002a.A.segments"

        tree = ET.parse(xml_path)
        root = tree.getroot()
        for seg in root.findall(".//{http://nite.sourceforge.net/}root/segment"):
            pass
        # Try direct children
        for seg in root.iter("segment"):
            start = seg.get("transcriber_start")
            end = seg.get("transcriber_end")
            if start is not None and end is not None:
                segments.append(Segment(
                    start=float(start),
                    end=float(end),
                    speaker=speaker,
                ))
    return sorted(segments, key=lambda s: s.start)


def extract_speaker_audio(audio: np.ndarray, segments: list[Segment],
                          speaker: str) -> np.ndarray:
    pieces = []
    for seg in segments:
        if seg.speaker != speaker:
            continue
        s = max(0, min(int(seg.start * SAMPLE_RATE), len(audio)))
        e = max(0, min(int(seg.end * SAMPLE_RATE), len(audio)))
        if e > s:
            pieces.append(audio[s:e])
    return np.concatenate(pieces) if pieces else np.array([], dtype=np.float32)


def split_into_chunks(audio: np.ndarray) -> list[np.ndarray]:
    chunk_samples = int(CHUNK_DURATION * SAMPLE_RATE)
    min_samples = int(MIN_CHUNK_DURATION * SAMPLE_RATE)
    chunks = []
    offset = 0
    while offset < len(audio):
        if len(audio) - offset < min_samples:
            break
        end = min(offset + chunk_samples, len(audio))
        chunks.append(audio[offset:end])
        offset += chunk_samples
    return chunks


def get_embedding(wav_path: str, emb_model: str | None = None) -> np.ndarray | None:
    cmd = [CLI, "embed", wav_path, "--raw"]
    if emb_model:
        cmd += ["--emb-model", emb_model]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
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


def find_meeting_groups(max_groups: int = 5) -> list[tuple[str, list[str]]]:
    """Find AMI meeting groups with 4 sessions and Mix-Headset audio."""
    # Collect all meetings with audio
    meetings = set()
    for d in AMI_ROOT.iterdir():
        if not d.is_dir():
            continue
        audio = d / "audio" / f"{d.name}.Mix-Headset.wav"
        if audio.exists():
            meetings.add(d.name)

    # Group by base (e.g., ES2002a -> ES2002)
    groups: dict[str, list[str]] = {}
    for m in meetings:
        base = m[:-1]
        groups.setdefault(base, []).append(m)

    # Filter to groups with exactly 4 sessions, sorted
    valid = []
    for base, meeting_list in sorted(groups.items()):
        if len(meeting_list) == 4:
            valid.append((base, sorted(meeting_list)))

    return valid[:max_groups]


def main():
    parser = argparse.ArgumentParser(
        description="Cross-recording speaker identification with AMI corpus")
    parser.add_argument("--groups", type=str, default=None,
                        help="Comma-separated group IDs (e.g., ES2002,IS1000)")
    parser.add_argument("--max-groups", type=int, default=5,
                        help="Max number of meeting groups to evaluate")
    parser.add_argument("--emb-model", type=str, default=None,
                        help="Path to CoreML embedding model (.mlpackage)")
    args = parser.parse_args()

    if args.groups:
        group_ids = args.groups.split(",")
        groups = []
        for gid in group_ids:
            meeting_list = sorted([
                m.name for m in AMI_ROOT.iterdir()
                if m.is_dir() and m.name.startswith(gid)
                and (m / "audio" / f"{m.name}.Mix-Headset.wav").exists()
            ])
            if meeting_list:
                groups.append((gid, meeting_list))
    else:
        groups = find_meeting_groups(max_groups=args.max_groups)

    if not groups:
        print("No valid meeting groups found")
        return

    total_meetings = sum(len(ms) for _, ms in groups)
    print(f"Cross-recording evaluation: {len(groups)} groups, {total_meetings} meetings")
    if args.emb_model:
        print(f"Using CoreML: {args.emb_model}")

    # Load actual participant IDs to handle label swaps
    identities = load_speaker_identities()
    swaps_found = 0
    for _, meeting_list in groups:
        if len(meeting_list) < 2:
            continue
        ref = identities.get(meeting_list[0], {})
        for mid in meeting_list[1:]:
            cur = identities.get(mid, {})
            for agent in ref:
                if agent in cur and ref[agent] != cur[agent]:
                    swaps_found += 1
    if swaps_found:
        print(f"Note: {swaps_found} label swaps detected across meetings (corrected)")
    print()

    # Collect all embeddings: (global_speaker_id, meeting_id, embedding)
    # global_speaker_id = actual participant ID (e.g., "MEE006")
    all_embeddings: list[tuple[str, str, np.ndarray]] = []
    # Per-meeting per-speaker centroids for identification test
    # {meeting_id: {global_name: centroid}}
    meeting_profiles: dict[str, dict[str, np.ndarray]] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for group_base, meeting_list in groups:
            print(f"Group {group_base}: {meeting_list}")

            for meeting_id in meeting_list:
                audio_path = AMI_ROOT / meeting_id / "audio" / f"{meeting_id}.Mix-Headset.wav"
                audio = read_wav(audio_path)
                segments = load_ami_segments(meeting_id)
                speakers = sorted(set(s.speaker for s in segments))
                id_map = identities.get(meeting_id, {})

                label_info = []
                for spk in speakers:
                    gname = id_map.get(spk, f"?{spk}")
                    label_info.append(f"{spk}={gname}")
                print(f"  {meeting_id}: {len(audio) / SAMPLE_RATE:.0f}s, "
                      f"speakers: {', '.join(label_info)}")

                profiles = {}
                for spk in speakers:
                    spk_audio = extract_speaker_audio(audio, segments, spk)
                    dur = len(spk_audio) / SAMPLE_RATE

                    if dur < MIN_SPEAKER_DURATION:
                        print(f"    {spk}: {dur:.1f}s (skipping, < {MIN_SPEAKER_DURATION}s)")
                        continue

                    chunks = split_into_chunks(spk_audio)[:MAX_CHUNKS_PER_SPEAKER]
                    global_id = id_map.get(spk, f"{group_base}_{spk}")

                    emb_list = []
                    for ci, chunk in enumerate(chunks):
                        chunk_path = Path(tmpdir) / f"{meeting_id}_{spk}_{ci}.wav"
                        write_wav(chunk_path, chunk)
                        emb = get_embedding(str(chunk_path), emb_model=args.emb_model)
                        if emb is not None:
                            all_embeddings.append((global_id, meeting_id, emb))
                            emb_list.append(emb)

                    if emb_list:
                        profiles[global_id] = np.mean(emb_list, axis=0)
                        print(f"    {spk} ({global_id}): {dur:.1f}s -> "
                              f"{len(chunks)} chunks, {len(emb_list)} embeddings")

                if profiles:
                    meeting_profiles[meeting_id] = profiles

            print()

    # === Evaluation 1: Cross-recording EER ===
    print("Computing cross-recording pairwise similarities...")
    positive_scores = []
    negative_scores = []

    n = len(all_embeddings)
    for i in range(n):
        for j in range(i + 1, n):
            # Only compare chunks from DIFFERENT meetings
            if all_embeddings[i][1] == all_embeddings[j][1]:
                continue
            sim = cosine_similarity(all_embeddings[i][2], all_embeddings[j][2])
            if all_embeddings[i][0] == all_embeddings[j][0]:
                positive_scores.append(sim)
            else:
                negative_scores.append(sim)

    print(f"  Cross-recording positive pairs: {len(positive_scores)}")
    print(f"  Cross-recording negative pairs: {len(negative_scores)}")

    if not positive_scores or not negative_scores:
        print("Not enough data for EER computation")
        return

    eer, thresh = compute_eer(positive_scores, negative_scores)
    pos = np.array(positive_scores)
    neg = np.array(negative_scores)

    # === Evaluation 2: Profile identification accuracy ===
    # For each pair of meetings in a group, use meeting A's profiles
    # to identify speakers in meeting B
    correct = 0
    total = 0
    identification_details = []

    skipped_missing = 0
    for group_base, meeting_list in groups:
        group_meetings = [m for m in meeting_list if m in meeting_profiles]
        for i in range(len(group_meetings)):
            for j in range(len(group_meetings)):
                if i == j:
                    continue
                enrolled = meeting_profiles[group_meetings[i]]
                test = meeting_profiles[group_meetings[j]]

                for test_spk, test_centroid in test.items():
                    # Skip if this speaker isn't in the enrollment set
                    if test_spk not in enrolled:
                        skipped_missing += 1
                        continue

                    best_match = None
                    best_sim = -1.0
                    for enrolled_spk, enrolled_centroid in enrolled.items():
                        sim = cosine_similarity(test_centroid, enrolled_centroid)
                        if sim > best_sim:
                            best_sim = sim
                            best_match = enrolled_spk

                    is_correct = (best_match == test_spk)
                    if is_correct:
                        correct += 1
                    total += 1
                    identification_details.append({
                        "enrolled": group_meetings[i],
                        "test": group_meetings[j],
                        "true_speaker": test_spk,
                        "predicted": best_match,
                        "similarity": best_sim,
                        "correct": is_correct,
                    })

    # === Print Results ===
    print()
    print("=" * 70)
    print("CROSS-RECORDING SPEAKER IDENTIFICATION")
    print("=" * 70)

    print(f"\n1. Cross-Recording EER (chunks from different meetings):")
    print(f"   EER: {eer * 100:.2f}%  at threshold {thresh:.4f}")
    print(f"   Positive (same speaker, diff meeting): "
          f"mean={pos.mean():.4f} std={pos.std():.4f} min={pos.min():.4f}")
    print(f"   Negative (diff speaker, diff meeting): "
          f"mean={neg.mean():.4f} std={neg.std():.4f} max={neg.max():.4f}")
    print(f"   Separation gap: {pos.mean() - neg.mean():.4f}")

    print(f"\n2. Profile Identification Accuracy:")
    print(f"   {correct}/{total} correct ({correct / total * 100:.1f}%)")
    if skipped_missing:
        print(f"   ({skipped_missing} tests skipped — speaker absent from enrollment meeting)")

    # Show failures
    failures = [d for d in identification_details if not d["correct"]]
    if failures:
        print(f"   Failures:")
        for f in failures:
            print(f"     {f['enrolled']} -> {f['test']}: "
                  f"true={f['true_speaker']} pred={f['predicted']} "
                  f"sim={f['similarity']:.4f}")
    else:
        print("   No failures!")

    # Cross-session profile stability
    print(f"\n3. Cross-Session Profile Stability:")
    for group_base, meeting_list in groups:
        group_meetings = [m for m in meeting_list if m in meeting_profiles]
        if len(group_meetings) < 2:
            continue
        all_speakers = set()
        for m in group_meetings:
            all_speakers.update(meeting_profiles[m].keys())

        for spk in sorted(all_speakers):
            centroids = []
            for m in group_meetings:
                if spk in meeting_profiles[m]:
                    centroids.append((m, meeting_profiles[m][spk]))
            if len(centroids) < 2:
                continue
            sims = []
            for a in range(len(centroids)):
                for b in range(a + 1, len(centroids)):
                    sims.append(cosine_similarity(centroids[a][1], centroids[b][1]))
            mean_sim = np.mean(sims)
            min_sim = np.min(sims)
            print(f"   {spk}: mean={mean_sim:.4f} "
                  f"min={min_sim:.4f} ({len(centroids)} meetings)")

    # Verdict (profile identification is the primary metric for fingerprinting)
    id_rate = correct / total if total > 0 else 0
    print()
    if id_rate > 0.95:
        print(f"VERDICT: Strong — {id_rate * 100:.1f}% identification accuracy")
        print("  Profile-averaged embeddings reliably identify speakers across recordings")
    elif id_rate > 0.85:
        print(f"VERDICT: Adequate — {id_rate * 100:.1f}% identification accuracy")
        print("  Works for most speakers; some similar-voice pairs may need more audio")
    else:
        print(f"VERDICT: Needs improvement — {id_rate * 100:.1f}% identification accuracy")
        print("  Consider better embedding model or more enrollment audio")
    if eer > 0.15:
        print(f"  Note: chunk-level EER is {eer * 100:.1f}% (noisy single chunks)")
        print("  Profile averaging is essential for reliable cross-session matching")
    print("=" * 70)


if __name__ == "__main__":
    main()
