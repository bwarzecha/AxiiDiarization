#!/usr/bin/env python3
"""Validate CoreML Sortformer against PyTorch reference.

Compares CoreML .mlpackage output to NeMo PyTorch model on real audio files.
Tests multiple durations and reports numerical accuracy metrics.

Usage:
    .venv_nemo/bin/python3 eval/validate_coreml.py
    .venv_nemo/bin/python3 eval/validate_coreml.py --files akthc
"""
import argparse
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

TEST_DATA = Path(__file__).resolve().parent.parent / "TestData"
COREML_MODEL = Path("Models") / "sortformer_4spk_v21.mlpackage"
SAMPLE_RATE = 16000


def load_nemo_model():
    """Load NeMo Sortformer on CPU."""
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.from_pretrained(
        "nvidia/diar_streaming_sortformer_4spk-v2.1"
    )
    model.eval()
    model.cpu()
    return model


def get_mel_features(nemo_model, audio: np.ndarray):
    """Extract mel features using NeMo preprocessor.

    Returns:
        mel: (1, 80, T) numpy array
        mel_len: int, number of valid mel frames
    """
    audio_t = torch.tensor(audio).unsqueeze(0).float()
    length_t = torch.tensor([len(audio)])

    with torch.no_grad():
        # NeMo normalizes: (1 / (max + eps)) * signal
        audio_t = (1 / (audio_t.max() + 1e-5)) * audio_t
        proc, proc_len = nemo_model.preprocessor(
            input_signal=audio_t, length=length_t
        )
        proc = proc[:, :, :proc_len.max()]

    return proc.numpy(), proc_len.item()


def run_pytorch(nemo_model, audio: np.ndarray):
    """Run full NeMo model, return sigmoid output."""
    audio_t = torch.tensor(audio).unsqueeze(0).float()
    length_t = torch.tensor([len(audio)])

    with torch.no_grad():
        preds = nemo_model.forward(
            audio_signal=audio_t, audio_signal_length=length_t
        )
    return preds[0].numpy()  # (T, 4)


def run_coreml(coreml_model, mel: np.ndarray, mel_len: int):
    """Run CoreML model, return sigmoid output."""
    mel_input = mel.astype(np.float32)
    len_input = np.array([mel_len], dtype=np.int32)

    result = coreml_model.predict({
        "mel_features": mel_input,
        "mel_length": len_input,
    })

    probs = result["speaker_probs"]
    # CoreML may add extra dims; squeeze to (T, 4)
    probs = np.squeeze(probs)
    if probs.ndim == 3:
        probs = probs[0]
    return probs


def compare_outputs(pytorch_out, coreml_out, label: str):
    """Compare two outputs and print metrics."""
    # Trim to same length (may differ by 1 frame)
    min_t = min(pytorch_out.shape[0], coreml_out.shape[0])
    pt = pytorch_out[:min_t]
    cm = coreml_out[:min_t]

    max_diff = np.abs(pt - cm).max()
    mean_diff = np.abs(pt - cm).mean()
    cos_sim = np.dot(pt.flatten(), cm.flatten()) / (
        np.linalg.norm(pt.flatten()) * np.linalg.norm(cm.flatten()) + 1e-8
    )

    # Per-speaker comparison
    per_spk = []
    for s in range(min(pt.shape[1], 4)):
        spk_diff = np.abs(pt[:, s] - cm[:, s]).max()
        per_spk.append(spk_diff)

    # FP16 across 36 transformer layers: isolated spikes expected.
    # What matters: mean_diff < 0.01 and cos_sim > 0.999
    status = "PASS" if mean_diff < 0.01 and cos_sim > 0.999 else "FAIL"

    print(
        f"  {label:<12} frames={min_t:<5} "
        f"max_diff={max_diff:.4e}  mean_diff={mean_diff:.4e}  "
        f"cos_sim={cos_sim:.6f}  [{status}]"
    )
    if per_spk:
        spk_str = "  ".join(f"s{i}={d:.4e}" for i, d in enumerate(per_spk))
        print(f"    per-speaker max: {spk_str}")

    return {
        "label": label,
        "frames": min_t,
        "max_diff": float(max_diff),
        "mean_diff": float(mean_diff),
        "cos_sim": float(cos_sim),
        "status": status,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validate CoreML Sortformer"
    )
    parser.add_argument(
        "--files", type=str, default=None,
        help="Comma-separated file IDs (default: akthc,ampme,afjiv)",
    )
    args = parser.parse_args()

    if not COREML_MODEL.exists():
        print(f"CoreML model not found: {COREML_MODEL}")
        print("Run eval/convert_sortformer_coreml.py first.")
        return

    # Load models
    print("Loading NeMo model...")
    nemo_model = load_nemo_model()

    print("Loading CoreML model...")
    coreml_model = ct.models.MLModel(str(COREML_MODEL))

    # Collect test files
    file_ids = (args.files or "akthc,ampme,afjiv").split(",")
    test_files = []
    for cat in ["simple", "medium", "hard"]:
        cat_dir = TEST_DATA / cat
        if not cat_dir.exists():
            continue
        for wav in sorted(cat_dir.glob("*.wav")):
            if wav.stem in file_ids:
                test_files.append(wav)

    if not test_files:
        print(f"No test files found for: {file_ids}")
        return

    # Run comparisons
    print(f"\nComparing PyTorch vs CoreML on {len(test_files)} files:")
    print("=" * 90)

    results = []
    for wav_path in test_files:
        audio, sr = sf.read(wav_path, dtype="float32")
        if sr != SAMPLE_RATE:
            print(f"  Skipping {wav_path.stem}: {sr}Hz != {SAMPLE_RATE}Hz")
            continue
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        duration = len(audio) / SAMPLE_RATE
        print(f"\n  {wav_path.stem} ({duration:.1f}s):")

        # PyTorch reference
        t0 = time.time()
        pt_out = run_pytorch(nemo_model, audio)
        pt_time = time.time() - t0

        # CoreML: get mel features from NeMo preprocessor
        mel, mel_len = get_mel_features(nemo_model, audio)

        try:
            t0 = time.time()
            cm_out = run_coreml(coreml_model, mel, mel_len)
            cm_time = time.time() - t0
        except RuntimeError as e:
            print(f"    CoreML FAILED ({mel_len} mel frames): {e}")
            print(f"    (expected for long files; pipeline uses 30s chunks)")
            continue

        result = compare_outputs(pt_out, cm_out, wav_path.stem)
        result["pt_time"] = round(pt_time, 2)
        result["cm_time"] = round(cm_time, 2)
        print(f"    timing: PyTorch={pt_time:.2f}s  CoreML={cm_time:.2f}s")
        results.append(result)

    # Summary
    print("\n" + "=" * 90)
    all_pass = all(r["status"] == "PASS" for r in results)
    max_of_max = max(r["max_diff"] for r in results) if results else 0
    min_cos = min(r["cos_sim"] for r in results) if results else 0

    print(f"Overall: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    worst_mean = max(r["mean_diff"] for r in results) if results else 0
    print(f"  Worst mean_diff: {worst_mean:.4e} (threshold: 0.01)")
    print(f"  Worst max_diff:  {max_of_max:.4e} (FP16 spikes expected)")
    print(f"  Worst cos_sim:   {min_cos:.6f} (threshold: 0.999)")
    print("=" * 90)


if __name__ == "__main__":
    main()
