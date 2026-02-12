#!/usr/bin/env python3
"""Sweep thresholds to find: how many labels before auto-match kicks in?

Breaks down user effort into:
- "New person" labels (unavoidable — first time seeing a GT speaker)
- "Phantom" labels (should have auto-matched but didn't)
- "Wrong" corrections (auto-matched to wrong person)
- "Auto OK" (correctly auto-matched, no user action needed)

Usage:
    .venv_nemo/bin/python3 eval/sim_threshold_sweep.py --files cjfer,wewoz
    .venv_nemo/bin/python3 eval/sim_threshold_sweep.py  # all files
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
            ad = data[offset + 8:offset + 8 + csz]
            return np.frombuffer(ad, dtype=np.int16).astype(np.float32) / 32768.0
        offset += 8 + csz + (csz % 2)
    raise ValueError(f"No data chunk in {path}")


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
    with open(LAST_RUN) as f:
        lr = json.load(f)
    r34 = {s["label"]: s["embedding"] for s in lr["speakers"]}
    return hyp, r34


_titanet = None


def load_titanet():
    global _titanet
    if _titanet is None:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
        print("Loading NeMo TitaNet-Large...", flush=True)
        _titanet = EncDecSpeakerLabelModel.from_pretrained(
            "nvidia/speakerverification_en_titanet_large")
        _titanet.eval()
    return _titanet


def get_titanet_emb(audio_np):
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
    total = 0
    for seg in sorted(hyp_segs, key=lambda s: s.start):
        if seg.speaker != spk:
            continue
        s = max(0, int(seg.start * SAMPLE_RATE))
        e = min(len(audio), int(seg.end * SAMPLE_RATE))
        if e > s:
            pieces.append(audio[s:e])
            total += e - s
            if total >= 30 * SAMPLE_RATE:
                break
    if not pieces:
        return None
    a = np.concatenate(pieces)[:30 * SAMPLE_RATE]
    if len(a) < SAMPLE_RATE // 2:
        p = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        p[:len(a)] = a
        a = p
    return a


def simulate(hyp_segs, embeddings, best_map, threshold):
    """Returns detailed event list with category: new_person, phantom_auto_ok,
    phantom_auto_wrong, phantom_no_match."""
    seen = []
    seen_set = set()
    for seg in sorted(hyp_segs, key=lambda s: s.start):
        if seg.speaker not in seen_set:
            seen_set.add(seg.speaker)
            seen.append(seg.speaker)

    profiles = {}  # gt_spk -> list of embeddings
    seen_gt = set()  # GT speakers we've created profiles for
    events = []

    for hyp_spk in seen:
        if hyp_spk not in embeddings:
            continue
        emb = embeddings[hyp_spk]
        actual_gt = best_map.get(hyp_spk)
        is_new_gt = actual_gt and actual_gt not in seen_gt

        # Try match
        best_p, best_sim = None, -1.0
        for gt_spk, emb_list in profiles.items():
            centroid = np.mean(emb_list, axis=0)
            centroid = centroid / max(np.linalg.norm(centroid), 1e-8)
            sim = cosine_sim(emb, centroid)
            if sim > best_sim:
                best_sim = sim
                best_p = gt_spk

        if best_p is not None and best_sim >= threshold:
            correct = (best_p == actual_gt)
            if correct:
                profiles[best_p].append(np.array(emb))
                cat = "new_person_auto" if is_new_gt else "phantom_auto_ok"
                if is_new_gt:
                    seen_gt.add(actual_gt)
                events.append((hyp_spk, cat, actual_gt, best_sim))
            else:
                if actual_gt:
                    if actual_gt not in profiles:
                        profiles[actual_gt] = []
                    profiles[actual_gt].append(np.array(emb))
                    seen_gt.add(actual_gt)
                cat = "new_person_wrong" if is_new_gt else "phantom_auto_wrong"
                events.append((hyp_spk, cat, actual_gt, best_sim))
        else:
            # Manual label
            if actual_gt:
                if actual_gt not in profiles:
                    profiles[actual_gt] = []
                profiles[actual_gt].append(np.array(emb))
                seen_gt.add(actual_gt)
            cat = "new_person" if is_new_gt else "phantom_no_match"
            events.append((hyp_spk, cat, actual_gt, best_sim))

    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", type=str, default=None)
    parser.add_argument("--model", default="both", choices=["titanet", "resnet34", "both"])
    args = parser.parse_args()

    file_filter = set(args.files.split(",")) if args.files else None
    test_files = []
    for cat in ["simple", "medium", "hard"]:
        d = TEST_DATA / cat
        if not d.exists():
            continue
        for w in sorted(d.glob("*.wav")):
            r = d / f"{w.stem}.rttm"
            if r.exists() and (not file_filter or w.stem in file_filter):
                test_files.append((w, r, cat))

    if not test_files:
        print("No test files found")
        sys.exit(1)

    thresholds = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    models_to_test = []
    if args.model in ("resnet34", "both"):
        models_to_test.append("ResNet34")
    if args.model in ("titanet", "both"):
        models_to_test.append("TitaNet")

    # Collect data per file
    file_data = []
    for wav_path, rttm_path, category in test_files:
        file_id = wav_path.stem
        gt_segs = load_rttm(rttm_path)
        n_gt = len(set(s.speaker for s in gt_segs))

        print(f"\n{file_id} ({category}, {n_gt} GT speakers)...", end=" ", flush=True)
        t0 = time.time()
        hyp_segs, r34_embs = run_pipeline(wav_path)
        n_hyp = len(set(s.speaker for s in hyp_segs))
        best_map = map_hyp_to_gt(gt_segs, hyp_segs)

        # Compute TitaNet embeddings if needed
        titanet_embs = {}
        if "TitaNet" in models_to_test:
            audio = read_wav(wav_path)
            for spk in sorted(set(s.speaker for s in hyp_segs)):
                sa = extract_speaker_audio(audio, hyp_segs, spk)
                if sa is not None:
                    titanet_embs[spk] = get_titanet_emb(sa).tolist()

        print(f"{n_hyp} predicted ({time.time() - t0:.1f}s)")

        file_data.append({
            "file_id": file_id, "category": category,
            "n_gt": n_gt, "n_hyp": n_hyp,
            "hyp_segs": hyp_segs, "best_map": best_map,
            "r34_embs": r34_embs, "titanet_embs": titanet_embs,
        })

    # Run sweep
    for model_name in models_to_test:
        print(f"\n{'=' * 90}")
        print(f"THRESHOLD SWEEP: {model_name}")
        print(f"{'=' * 90}")

        # Header
        print(f"\n{'File':<8} {'GT':>3} {'Pred':>4} │", end="")
        for t in thresholds:
            print(f" {'t=' + str(t):>8}", end="")
        print()
        print("-" * (18 + 9 * len(thresholds)))

        # Per-file, per-threshold: show "effort / total (wrong)"
        totals = {t: {"new": 0, "phantom_ok": 0, "phantom_wrong": 0,
                       "phantom_no": 0, "effort": 0, "total": 0} for t in thresholds}

        for fd in file_data:
            embs = fd["r34_embs"] if model_name == "ResNet34" else fd["titanet_embs"]
            print(f"{fd['file_id']:<8} {fd['n_gt']:>3} {fd['n_hyp']:>4} │", end="")

            for t in thresholds:
                events = simulate(fd["hyp_segs"], embs, fd["best_map"], t)
                new_person = sum(1 for _, c, _, _ in events
                                 if c in ("new_person", "new_person_wrong", "new_person_auto"))
                p_ok = sum(1 for _, c, _, _ in events if c == "phantom_auto_ok")
                p_wrong = sum(1 for _, c, _, _ in events if c == "phantom_auto_wrong")
                p_no = sum(1 for _, c, _, _ in events if c == "phantom_no_match")
                nw = sum(1 for _, c, _, _ in events if c == "new_person_wrong")
                effort = new_person + p_wrong + p_no  # manual labels + corrections
                total = len(events)

                totals[t]["new"] += new_person
                totals[t]["phantom_ok"] += p_ok
                totals[t]["phantom_wrong"] += p_wrong
                totals[t]["phantom_no"] += p_no
                totals[t]["effort"] += effort
                totals[t]["total"] += total

                # Show: effort/total (wrong)
                if p_wrong > 0:
                    print(f" {effort:>3}/{total}({p_wrong})", end="")
                else:
                    print(f" {effort:>3}/{total:<3}", end="")
            print()

        # Totals
        print("-" * (18 + 9 * len(thresholds)))
        print(f"{'TOTAL':<8} {'':>3} {'':>4} │", end="")
        for t in thresholds:
            tt = totals[t]
            if tt["phantom_wrong"] > 0:
                print(f" {tt['effort']:>3}/{tt['total']}({tt['phantom_wrong']})", end="")
            else:
                print(f" {tt['effort']:>3}/{tt['total']:<3}", end="")
        print()

        # Detailed breakdown at each threshold
        print(f"\nBreakdown:")
        print(f"{'Threshold':>10} {'Effort':>7} {'NewPerson':>10} "
              f"{'AutoOK':>7} {'AutoWrong':>10} {'NoMatch':>8} {'Accuracy':>9}")
        print("-" * 70)
        for t in thresholds:
            tt = totals[t]
            auto_attempts = tt["phantom_ok"] + tt["phantom_wrong"]
            acc = tt["phantom_ok"] / auto_attempts * 100 if auto_attempts > 0 else 0
            print(f"{t:>10.2f} {tt['effort']:>7} {tt['new']:>10} "
                  f"{tt['phantom_ok']:>7} {tt['phantom_wrong']:>10} "
                  f"{tt['phantom_no']:>8} {acc:>8.0f}%")

        # Find sweet spot
        best_t = None
        best_score = -1
        for t in thresholds:
            tt = totals[t]
            if tt["phantom_wrong"] == 0:
                score = tt["phantom_ok"]  # maximize auto-matches with 0 errors
                if score > best_score:
                    best_score = score
                    best_t = t

        if best_t:
            bt = totals[best_t]
            print(f"\nBest zero-error threshold: {best_t}")
            print(f"  {bt['phantom_ok']} phantoms auto-resolved correctly")
            print(f"  {bt['phantom_no']} phantoms need manual label")
            print(f"  {bt['new']} new-person labels (unavoidable)")
            print(f"  Total effort: {bt['effort']} actions "
                  f"(minimum possible: {bt['new']})")


if __name__ == "__main__":
    main()
