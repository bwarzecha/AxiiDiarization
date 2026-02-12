#!/usr/bin/env python3
"""Show detailed progressive labeling for cjfer with TitaNet at t=0.25.
Shows exactly which GT speaker each event belongs to and profile growth."""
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

CLI = ".build/xcode/Build/Products/Release/DiarCLI"
SORTFORMER_MODEL = "Models/sortformer_4spk_v21.mlpackage"
EMB_MODEL = "Models/wespeaker_resnet34.mlpackage"
TEST_DATA = Path(__file__).resolve().parent.parent / "TestData"
LAST_RUN = Path(tempfile.gettempdir()) / "diar_last_run.json"
SAMPLE_RATE = 16000
THRESHOLD = 0.25


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


def load_rttm(p):
    segs = []
    for line in p.read_text().strip().split("\n"):
        if not line.startswith("SPEAKER"):
            continue
        parts = line.split()
        s = float(parts[3])
        segs.append(Segment(start=s, end=s + float(parts[4]), speaker=parts[7]))
    return segs


def read_wav(path):
    data = path.read_bytes()
    offset = 12
    while offset < len(data) - 8:
        cid = data[offset:offset + 4]
        csz = struct.unpack('<I', data[offset + 4:offset + 8])[0]
        if cid == b'data':
            return np.frombuffer(data[offset + 8:offset + 8 + csz], dtype=np.int16).astype(np.float32) / 32768.0
        offset += 8 + csz + (csz % 2)


def write_wav(path, samples):
    si = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    ab = si.tobytes()
    with open(path, 'wb') as f:
        f.write(b'RIFF')
        f.write(struct.pack('<I', 36 + len(ab)))
        f.write(b'WAVEfmt ')
        f.write(struct.pack('<IHHIIHH', 16, 1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16))
        f.write(b'data')
        f.write(struct.pack('<I', len(ab)))
        f.write(ab)


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 1e-8 and nb > 1e-8 else 0.0


def map_hyp_to_gt(gt_segs, hyp_segs):
    res = 0.1
    mt = max(max((s.end for s in gt_segs), default=0), max((s.end for s in hyp_segs), default=0))
    nf = int(mt / res) + 1
    rf, hf = [None] * nf, [None] * nf
    for s in gt_segs:
        for i in range(int(s.start / res), min(int(s.end / res), nf)):
            rf[i] = s.speaker
    for s in hyp_segs:
        for i in range(int(s.start / res), min(int(s.end / res), nf)):
            hf[i] = s.speaker
    ph = {}
    for r, h in zip(rf, hf):
        if r and h:
            ph.setdefault(h, {})
            ph[h][r] = ph[h].get(r, 0) + 1
    return {h: max(gc, key=gc.get) for h, gc in ph.items()}


def run_pipeline(wav_path):
    cmd = [CLI, "run", str(wav_path), "--sortformer-model", SORTFORMER_MODEL,
           "--emb-model", EMB_MODEL, "--window-duration", "10",
           "--min-active-ratio", "0.05", "--clustering-threshold", "0.5"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    hyp = []
    for line in result.stdout.split("\n"):
        m = re.match(r"\s+(SPEAKER_\d+): ([\d.]+)s - ([\d.]+)s", line)
        if m:
            hyp.append(Segment(start=float(m.group(2)), end=float(m.group(3)), speaker=m.group(1)))
    return hyp


_titanet = None


def load_titanet():
    global _titanet
    if _titanet is None:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
        print("Loading TitaNet-Large...", flush=True)
        _titanet = EncDecSpeakerLabelModel.from_pretrained(
            "nvidia/speakerverification_en_titanet_large")
        _titanet.eval()
    return _titanet


def get_emb(audio_np):
    model = load_titanet()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        write_wav(Path(f.name), audio_np)
        tmp = f.name
    try:
        return model.get_embedding(tmp).cpu().numpy().flatten()
    finally:
        Path(tmp).unlink(missing_ok=True)


def extract_speaker_audio(audio, hyp_segs, spk):
    pieces = []
    total_dur = 0.0
    for seg in sorted(hyp_segs, key=lambda s: s.start):
        if seg.speaker != spk:
            continue
        s = max(0, int(seg.start * SAMPLE_RATE))
        e = min(len(audio), int(seg.end * SAMPLE_RATE))
        if e > s:
            pieces.append(audio[s:e])
            total_dur += (e - s) / SAMPLE_RATE
            if total_dur >= 30:
                break
    if not pieces:
        return None, 0
    a = np.concatenate(pieces)[:30 * SAMPLE_RATE]
    if len(a) < SAMPLE_RATE // 2:
        p = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        p[:len(a)] = a
        a = p
    return a, total_dur


def main():
    # Run on cjfer
    wav = TEST_DATA / "hard" / "cjfer.wav"
    rttm = TEST_DATA / "hard" / "cjfer.rttm"

    print("Running pipeline on cjfer...")
    hyp_segs = run_pipeline(wav)
    gt_segs = load_rttm(rttm)
    best_map = map_hyp_to_gt(gt_segs, hyp_segs)
    audio = read_wav(wav)

    # Get speaker order + audio duration
    seen = []
    seen_set = set()
    for seg in sorted(hyp_segs, key=lambda s: s.start):
        if seg.speaker not in seen_set:
            seen_set.add(seg.speaker)
            seen.append(seg.speaker)

    # Compute TitaNet embeddings + durations
    print("Computing TitaNet embeddings...")
    embeddings = {}
    durations = {}
    for spk in seen:
        sa, dur = extract_speaker_audio(audio, hyp_segs, spk)
        if sa is not None:
            embeddings[spk] = get_emb(sa)
            durations[spk] = dur

    # Progressive simulation with detailed output
    print(f"\nProgressive labeling (TitaNet, threshold={THRESHOLD})")
    print(f"cjfer: 15 GT speakers, {len(seen)} predicted\n")

    profiles = {}  # gt_spk -> list of np arrays
    seen_gt = set()
    gt_encounter_count = {}  # how many times each GT speaker has been seen

    print(f"{'#':>3} {'Pred':>12} {'GT':>6} {'Dur':>5} {'Action':>15} "
          f"{'Sim':>5} {'Profile':>25}")
    print("-" * 80)

    for idx, hyp_spk in enumerate(seen, 1):
        if hyp_spk not in embeddings:
            continue

        emb = embeddings[hyp_spk]
        actual_gt = best_map.get(hyp_spk, "?")
        dur = durations.get(hyp_spk, 0)
        is_new_gt = actual_gt != "?" and actual_gt not in seen_gt

        gt_encounter_count[actual_gt] = gt_encounter_count.get(actual_gt, 0) + 1
        encounter_n = gt_encounter_count[actual_gt]

        # Try match
        best_p, best_sim = None, -1.0
        for gt_spk, emb_list in profiles.items():
            centroid = np.mean(emb_list, axis=0)
            centroid = centroid / max(np.linalg.norm(centroid), 1e-8)
            sim = cosine_sim(emb, centroid)
            if sim > best_sim:
                best_sim = sim
                best_p = gt_spk

        if best_p is not None and best_sim >= THRESHOLD:
            correct = (best_p == actual_gt)
            if correct:
                profiles[best_p].append(emb)
                n_embs = len(profiles[best_p])
                action = "AUTO OK"
                profile_info = f"{best_p} now {n_embs} embs"
                if is_new_gt:
                    seen_gt.add(actual_gt)
            else:
                action = "AUTO WRONG"
                if actual_gt != "?":
                    if actual_gt not in profiles:
                        profiles[actual_gt] = []
                    profiles[actual_gt].append(emb)
                    seen_gt.add(actual_gt)
                profile_info = f"matched {best_p}, actual {actual_gt}"
        else:
            if is_new_gt:
                action = "NEW PERSON"
                seen_gt.add(actual_gt)
            else:
                action = "PHANTOM LABEL"

            if actual_gt != "?":
                if actual_gt not in profiles:
                    profiles[actual_gt] = []
                profiles[actual_gt].append(emb)
            n_embs = len(profiles.get(actual_gt, []))
            profile_info = f"{actual_gt} now {n_embs} embs"
            if best_p:
                profile_info += f" (best: {best_p} {best_sim:.3f})"

        marker = ""
        if action == "AUTO OK":
            marker = "  ✓"
        elif action == "AUTO WRONG":
            marker = "  ✗"
        elif action == "PHANTOM LABEL":
            marker = "  ?"

        print(f"{idx:>3} {hyp_spk:>12} {actual_gt:>6} {dur:>4.1f}s "
              f"{action:>15} {best_sim:>5.3f} {profile_info}{marker}")

    # Summary: which GT speakers have how many embeddings?
    print(f"\n{'=' * 80}")
    print("Final profile state:")
    for gt_spk in sorted(profiles):
        n = len(profiles[gt_spk])
        encounters = gt_encounter_count.get(gt_spk, 0)
        print(f"  {gt_spk}: {n} embeddings (from {encounters} encounters)")


if __name__ == "__main__":
    main()
