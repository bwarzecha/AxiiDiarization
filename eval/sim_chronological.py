#!/usr/bin/env python3
"""Chronological segment-by-segment labeling simulation.

Goes through predicted segments in time order. For each segment:
1. Accumulate audio for that speaker
2. If speaker has < min_duration of audio, skip matching (mark "too short")
3. If speaker has enough audio, compute embedding and try to match
4. Show what happens at each step

Supports multiple matching strategies:
- centroid: cosine sim against L2-normalized mean (current approach)
- max_pair: max cosine sim against any individual embedding
- mean_pair: average cosine sim against all embeddings
- min_pair: min cosine sim against all embeddings (most conservative)

Usage:
    .venv_nemo/bin/python3 eval/sim_chronological.py --files cjfer --verbose
    .venv_nemo/bin/python3 eval/sim_chronological.py --sweep-duration
    .venv_nemo/bin/python3 eval/sim_chronological.py --sweep-strategy
"""
import argparse
import json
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
SAMPLE_RATE = 16000


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


def load_rttm(path):
    segs = []
    for line in path.read_text().strip().split("\n"):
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
            return np.frombuffer(
                data[offset + 8:offset + 8 + csz], dtype=np.int16,
            ).astype(np.float32) / 32768.0
        offset += 8 + csz + (csz % 2)
    raise ValueError(f"No data chunk in {path}")


def write_wav(path, samples):
    si = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    ab = si.tobytes()
    with open(path, 'wb') as f:
        f.write(b'RIFF')
        f.write(struct.pack('<I', 36 + len(ab)))
        f.write(b'WAVEfmt ')
        f.write(struct.pack(
            '<IHHIIHH', 16, 1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16,
        ))
        f.write(b'data')
        f.write(struct.pack('<I', len(ab)))
        f.write(ab)


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def map_hyp_to_gt(gt_segs, hyp_segs):
    res = 0.1
    mt = max(
        max((s.end for s in gt_segs), default=0),
        max((s.end for s in hyp_segs), default=0),
    )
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
    cmd = [
        CLI, "run", str(wav_path),
        "--sortformer-model", SORTFORMER_MODEL,
        "--emb-model", EMB_MODEL,
        "--window-duration", "10",
        "--min-active-ratio", "0.05",
        "--clustering-threshold", "0.5",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    hyp = []
    for line in result.stdout.split("\n"):
        m = re.match(r"\s+(SPEAKER_\d+): ([\d.]+)s - ([\d.]+)s", line)
        if m:
            hyp.append(Segment(
                start=float(m.group(2)),
                end=float(m.group(3)),
                speaker=m.group(1),
            ))
    return hyp


_titanet = None


def load_titanet():
    global _titanet
    if _titanet is None:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
        print("Loading TitaNet-Large...", flush=True)
        _titanet = EncDecSpeakerLabelModel.from_pretrained(
            "nvidia/speakerverification_en_titanet_large",
        )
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


def prepare_audio(audio_np):
    """Pad to minimum 0.5s if needed."""
    min_len = SAMPLE_RATE // 2
    if len(audio_np) < min_len:
        padded = np.zeros(min_len, dtype=np.float32)
        padded[:len(audio_np)] = audio_np
        return padded
    return audio_np


def match_profile(emb, emb_list, strategy):
    """Compute similarity between emb and a profile's embedding list.

    Strategies:
    - centroid: cosine sim against normalized mean
    - max_pair: max cosine sim against any embedding
    - mean_pair: mean cosine sim against all embeddings
    - min_pair: min cosine sim against all embeddings
    """
    if not emb_list:
        return -1.0
    if strategy == "centroid":
        centroid = np.mean(emb_list, axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-8)
        return cosine_sim(emb, centroid)
    sims = [cosine_sim(emb, e) for e in emb_list]
    if strategy == "max_pair":
        return max(sims)
    if strategy == "mean_pair":
        return sum(sims) / len(sims)
    if strategy == "min_pair":
        return min(sims)
    raise ValueError(f"Unknown strategy: {strategy}")


STRATEGIES = ["centroid", "max_pair", "mean_pair", "min_pair"]


def simulate_file(
    wav_path, rttm_path, min_duration, threshold, verbose,
    strategy="centroid",
):
    """Simulate chronological labeling.

    Two separate uses of min_duration:
    - MATCHING: always try (even short audio) — threshold handles noise
    - ADDING TO PROFILE: only when duration >= min_duration (reliable embs)

    When a labeled speaker later crosses min_duration, their embedding
    gets added to the profile (strengthening it for future matches).
    """
    file_id = wav_path.stem
    gt_segs = load_rttm(rttm_path)
    gt_speakers = sorted(set(s.speaker for s in gt_segs))

    hyp_segs = run_pipeline(wav_path)
    hyp_speakers_set = set(s.speaker for s in hyp_segs)
    best_map = map_hyp_to_gt(gt_segs, hyp_segs)
    audio = read_wav(wav_path)

    # Per predicted speaker tracking
    spk_audio = {}  # pred_spk -> list of audio chunks
    spk_duration = {}  # pred_spk -> total seconds accumulated
    spk_gt_label = {}  # pred_spk -> GT speaker assigned (by user or auto)
    spk_has_emb = {}  # pred_spk -> True if embedding added to profile

    # Profiles: gt_spk -> list of embeddings (for matching)
    profiles = {}

    # Events: (type, pred_spk, actual_gt)
    events = []

    sorted_segs = sorted(hyp_segs, key=lambda s: s.start)

    if verbose:
        print(f"\n{'#':>3} {'Time':>12} {'Pred':>12} {'GT':>6} "
              f"{'SegDur':>6} {'TotDur':>7} {'Action':>18} {'Detail'}")
        print("-" * 105)

    for idx, seg in enumerate(sorted_segs, 1):
        pred_spk = seg.speaker
        seg_dur = seg.end - seg.start
        actual_gt = best_map.get(pred_spk, "?")

        # Accumulate audio for this predicted speaker
        s_idx = max(0, int(seg.start * SAMPLE_RATE))
        e_idx = min(len(audio), int(seg.end * SAMPLE_RATE))
        if e_idx <= s_idx:
            continue

        chunk = audio[s_idx:e_idx]
        if pred_spk not in spk_audio:
            spk_audio[pred_spk] = []
            spk_duration[pred_spk] = 0.0
        spk_audio[pred_spk].append(chunk)
        prev_dur = spk_duration[pred_spk]
        spk_duration[pred_spk] += (e_idx - s_idx) / SAMPLE_RATE
        total_dur = spk_duration[pred_spk]

        # --- Already labeled speaker ---
        if pred_spk in spk_gt_label:
            gt_label = spk_gt_label[pred_spk]

            # Did we just cross min_duration? Add embedding to profile.
            crossed = prev_dur < min_duration <= total_dur
            if crossed and not spk_has_emb.get(pred_spk):
                all_audio = np.concatenate(
                    spk_audio[pred_spk],
                )[:30 * SAMPLE_RATE]
                emb = get_emb(prepare_audio(all_audio))
                if gt_label not in profiles:
                    profiles[gt_label] = []
                profiles[gt_label].append(emb)
                spk_has_emb[pred_spk] = True
                action = "PROFILE UPDATE"
                detail = (f"{gt_label} now {len(profiles[gt_label])} embs "
                          f"(crossed {min_duration:.1f}s)")
            else:
                action = "SKIP"
                detail = f"-> {gt_label}"

            events.append(("already_labeled", pred_spk, actual_gt))
            if verbose:
                print(f"{idx:>3} {seg.start:>5.1f}-{seg.end:<5.1f} "
                      f"{pred_spk:>12} {actual_gt:>6} {seg_dur:>5.1f}s "
                      f"{total_dur:>6.1f}s {action:>18} {detail}")
            continue

        # --- New speaker: always try auto-match ---
        all_audio = np.concatenate(spk_audio[pred_spk])[:30 * SAMPLE_RATE]
        emb = get_emb(prepare_audio(all_audio))
        is_reliable = total_dur >= min_duration

        best_p, best_sim = None, -1.0
        for gt_spk, emb_list in profiles.items():
            sim = match_profile(emb, emb_list, strategy)
            if sim > best_sim:
                best_sim = sim
                best_p = gt_spk

        if best_p is not None and best_sim >= threshold:
            correct = (best_p == actual_gt)
            if correct:
                # Auto-match correct — no dropdown pick!
                spk_gt_label[pred_spk] = best_p
                if is_reliable:
                    profiles[best_p].append(emb)
                    spk_has_emb[pred_spk] = True
                n_emb = len(profiles.get(best_p, []))
                dur_note = "" if is_reliable else f" ({total_dur:.1f}s)"
                action = "AUTO OK"
                detail = (f"-> {best_p} (sim={best_sim:.3f}, "
                          f"{n_emb} embs){dur_note}")
                events.append(("auto_ok", pred_spk, actual_gt))
            else:
                # Auto-match wrong — user corrects via dropdown
                spk_gt_label[pred_spk] = actual_gt
                if actual_gt != "?" and is_reliable:
                    if actual_gt not in profiles:
                        profiles[actual_gt] = []
                    profiles[actual_gt].append(emb)
                    spk_has_emb[pred_spk] = True
                action = "DROPDOWN (wrong)"
                detail = (f"suggested {best_p}, actual {actual_gt} "
                          f"(sim={best_sim:.3f})")
                events.append(("auto_wrong", pred_spk, actual_gt))
        else:
            # No match — user picks from dropdown
            spk_gt_label[pred_spk] = actual_gt
            if actual_gt != "?" and is_reliable:
                if actual_gt not in profiles:
                    profiles[actual_gt] = []
                profiles[actual_gt].append(emb)
                spk_has_emb[pred_spk] = True
            sim_info = (
                f"best={best_p}@{best_sim:.3f}" if best_p
                else "no profiles yet"
            )
            dur_note = "" if is_reliable else f" [{total_dur:.1f}s]"
            action = "DROPDOWN"
            detail = f"-> {actual_gt} ({sim_info}){dur_note}"
            events.append(("dropdown", pred_spk, actual_gt))

        if verbose:
            marker = ""
            if "AUTO OK" in action:
                marker = " OK"
            elif "wrong" in action:
                marker = " !!!"
            print(f"{idx:>3} {seg.start:>5.1f}-{seg.end:<5.1f} "
                  f"{pred_spk:>12} {actual_gt:>6} {seg_dur:>5.1f}s "
                  f"{total_dur:>6.1f}s {action:>18} {detail}{marker}")

    # Count dropdown picks (the metric the user cares about)
    dropdown = sum(1 for e in events if e[0] == "dropdown")
    auto_ok = sum(1 for e in events if e[0] == "auto_ok")
    auto_wrong = sum(1 for e in events if e[0] == "auto_wrong")
    already = sum(1 for e in events if e[0] == "already_labeled")
    total_picks = dropdown + auto_wrong
    total_segs = len(sorted_segs)

    return {
        "file_id": file_id,
        "gt_speakers": len(gt_speakers),
        "hyp_speakers": len(hyp_speakers_set),
        "total_segs": total_segs,
        "dropdown": dropdown,
        "auto_ok": auto_ok,
        "auto_wrong": auto_wrong,
        "already_labeled": already,
        "total_picks": total_picks,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Chronological segment-by-segment labeling simulation",
    )
    parser.add_argument("--files", type=str, default=None)
    parser.add_argument(
        "--min-duration", type=float, default=2.0,
        help="Min audio duration (s) before attempting match (default: 2.0)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.25,
        help="Cosine similarity threshold for auto-match (default: 0.25)",
    )
    parser.add_argument(
        "--strategy", type=str, default="centroid",
        choices=STRATEGIES,
        help="Matching strategy (default: centroid)",
    )
    parser.add_argument(
        "--sweep-duration", action="store_true",
        help="Sweep min-duration values [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]",
    )
    parser.add_argument(
        "--sweep-strategy", action="store_true",
        help="Compare all matching strategies",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show per-segment detail (only for single file)",
    )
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

    if args.sweep_strategy:
        print(f"Strategy comparison (min_dur={args.min_duration}s)")
        thresholds = [0.20, 0.25, 0.30, 0.35, 0.40]
        print(f"\n{'Strategy':<12} {'Thresh':>6} {'Manual':>7} "
              f"{'AutoOK':>7} {'Wrong':>6} {'Accuracy':>9}")
        print("-" * 55)

        for strat in STRATEGIES:
            for t in thresholds:
                total_m, total_ok, total_w = 0, 0, 0
                for wav, rttm, cat in test_files:
                    r = simulate_file(
                        wav, rttm, args.min_duration, t,
                        verbose=False, strategy=strat,
                    )
                    total_m += r["total_picks"]
                    total_ok += r["auto_ok"]
                    total_w += r["auto_wrong"]
                auto_att = total_ok + total_w
                acc = total_ok / auto_att * 100 if auto_att > 0 else 0
                wrong_flag = " !!!" if total_w > 0 else ""
                print(f"{strat:<12} {t:>6.2f} {total_m:>7} "
                      f"{total_ok:>7} {total_w:>6} {acc:>8.0f}%{wrong_flag}")
            print()

    elif args.sweep_duration:
        durations = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
        print(f"Duration sweep (threshold={args.threshold}, "
              f"strategy={args.strategy})")
        print(f"{'File':<8} {'GT':>3} {'Pred':>4} {'Segs':>5} |", end="")
        for d in durations:
            print(f" {d:>4.1f}s", end="")
        print()
        print("-" * (24 + 6 * len(durations)))

        totals = {d: {"manual": 0, "auto_ok": 0, "wrong": 0, "segs": 0}
                  for d in durations}

        for wav, rttm, cat in test_files:
            fid = wav.stem
            first_result = None
            print(f"{fid:<8}", end="", flush=True)

            for d in durations:
                r = simulate_file(
                    wav, rttm, d, args.threshold,
                    verbose=False, strategy=args.strategy,
                )
                if first_result is None:
                    first_result = r
                    print(f" {r['gt_speakers']:>3} {r['hyp_speakers']:>4} "
                          f"{r['total_segs']:>5} |", end="")
                wrong_str = (
                    f"({r['auto_wrong']})" if r['auto_wrong'] > 0 else ""
                )
                print(f" {r['total_picks']:>3}{wrong_str:<3}", end="")

                totals[d]["manual"] += r["total_picks"]
                totals[d]["auto_ok"] += r["auto_ok"]
                totals[d]["wrong"] += r["auto_wrong"]
                totals[d]["segs"] += r["total_segs"]
            print()

        print("-" * (24 + 6 * len(durations)))
        print(f"{'TOTAL':<8} {'':>3} {'':>4} {'':>5} |", end="")
        for d in durations:
            t = totals[d]
            wrong_str = f"({t['wrong']})" if t['wrong'] > 0 else ""
            print(f" {t['manual']:>3}{wrong_str:<3}", end="")
        print()

        print(f"\nBreakdown:")
        print(f"{'MinDur':>7} {'Manual':>7} {'AutoOK':>7} "
              f"{'Wrong':>6} {'Accuracy':>9}")
        print("-" * 42)
        for d in durations:
            t = totals[d]
            auto_attempts = t["auto_ok"] + t["wrong"]
            acc = (
                t["auto_ok"] / auto_attempts * 100 if auto_attempts > 0
                else 0
            )
            print(f"{d:>6.1f}s {t['manual']:>7} {t['auto_ok']:>7} "
                  f"{t['wrong']:>6} {acc:>8.0f}%")

    else:
        verbose = args.verbose and len(test_files) == 1
        print(f"Chronological labeling (min_dur={args.min_duration}s, "
              f"threshold={args.threshold}, strategy={args.strategy})")
        print(f"Files: {len(test_files)}\n")

        all_results = []
        for wav, rttm, cat in test_files:
            print(f"Processing {wav.stem} ({cat})...", flush=True)
            t0 = time.time()
            r = simulate_file(
                wav, rttm, args.min_duration, args.threshold, verbose,
                strategy=args.strategy,
            )
            elapsed = time.time() - t0
            all_results.append(r)

            print(f"  {r['gt_speakers']} GT, {r['hyp_speakers']} pred, "
                  f"{r['total_segs']} segments")
            print(f"  Dropdown picks: {r['total_picks']} "
                  f"(no-match={r['dropdown']}, "
                  f"wrong-fix={r['auto_wrong']})")
            print(f"  Auto-resolved: {r['auto_ok']}, "
                  f"Already labeled: {r['already_labeled']}")
            print(f"  ({elapsed:.1f}s)\n")

        # Summary
        print(f"{'=' * 70}")
        print(f"SUMMARY (min_dur={args.min_duration}s, t={args.threshold}, "
              f"strategy={args.strategy})")
        print(f"{'=' * 70}")
        print(f"{'File':<8} {'GT':>3} {'Pred':>4} {'Segs':>5} "
              f"{'Picks':>6} {'Auto':>5} {'Wrong':>6} {'Skip':>5}")
        print("-" * 55)
        for r in all_results:
            print(f"{r['file_id']:<8} {r['gt_speakers']:>3} "
                  f"{r['hyp_speakers']:>4} {r['total_segs']:>5} "
                  f"{r['total_picks']:>6} {r['auto_ok']:>5} "
                  f"{r['auto_wrong']:>6} {r['already_labeled']:>5}")

        # Totals
        print("-" * 55)
        t_picks = sum(r["total_picks"] for r in all_results)
        t_auto = sum(r["auto_ok"] for r in all_results)
        t_wrong = sum(r["auto_wrong"] for r in all_results)
        t_already = sum(r["already_labeled"] for r in all_results)
        t_segs = sum(r["total_segs"] for r in all_results)
        t_gt = sum(r["gt_speakers"] for r in all_results)

        print(f"{'TOTAL':<8} {t_gt:>3} {'':>4} {t_segs:>5} "
              f"{t_picks:>6} {t_auto:>5} {t_wrong:>6} {t_already:>5}")

        auto_attempts = t_auto + t_wrong
        acc = t_auto / auto_attempts * 100 if auto_attempts > 0 else 0
        print(f"\nDropdown picks: {t_picks} "
              f"(ideal minimum: {t_gt})")
        print(f"Auto-resolved: {t_auto} "
              f"({acc:.0f}% accuracy, {t_wrong} wrong)")
        print(f"Segments skipped (already known): "
              f"{t_already} / {t_segs}")


if __name__ == "__main__":
    main()
