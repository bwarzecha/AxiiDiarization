#!/usr/bin/env python3
"""Convert NeMo Sortformer to CoreML .mlpackage for ANE inference.

Converts the encoder + transformer + sigmoid head (mel features -> speaker probs).
Mel spectrogram computation is handled in Swift (NeMoFBank.swift).

Usage:
    .venv_nemo/bin/python3 eval/convert_sortformer_coreml.py
    .venv_nemo/bin/python3 eval/convert_sortformer_coreml.py --batch-size 4 --mel-frames 1024
    .venv_nemo/bin/python3 eval/convert_sortformer_coreml.py --fp16  # Experimental
"""
import argparse
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ID = "nvidia/diar_streaming_sortformer_4spk-v2.1"
OUTPUT_DIR = Path("Models")
OUTPUT_NAME = "sortformer_4spk_v21.mlpackage"

# Sortformer uses 8x subsampling in the Conformer encoder
SUBSAMPLING_FACTOR = 8
NUM_SPEAKERS = 4
MEL_FEATURES = 128  # v2.1 uses 128 mel bins (v1 used 80)


class SortformerOfflineWrapper(nn.Module):
    """Traceable wrapper for offline Sortformer inference.

    Takes mel spectrogram features and returns speaker sigmoid probabilities.
    Wraps: ConformerEncoder -> encoder_proj -> TransformerEncoder -> sigmoid head.

    Input:  mel_features (B, 128, T) — mel spectrogram from NeMoFBank
    Output: speaker_probs (B, T_out, 4) — per-frame speaker probabilities
    """

    def __init__(self, nemo_model):
        super().__init__()
        self.encoder = nemo_model.encoder
        self.encoder_proj = nemo_model.sortformer_modules.encoder_proj
        self.transformer_encoder = nemo_model.transformer_encoder
        self.first_hidden = nemo_model.sortformer_modules.first_hidden_to_hidden
        self.final_linear = nemo_model.sortformer_modules.single_hidden_to_spks

    def forward(self, mel_features: torch.Tensor, mel_length: torch.Tensor):
        """Forward pass from mel features to speaker probabilities.

        Args:
            mel_features: (1, 128, T) mel spectrogram
            mel_length: (1,) number of valid mel frames
        """
        # ConformerEncoder: (1, 128, T) -> (1, 512, T/8)
        enc_out, enc_len = self.encoder(
            audio_signal=mel_features, length=mel_length
        )
        # (1, 512, T/8) -> (1, T/8, 512) -> proj -> (1, T/8, 192)
        enc_out = enc_out.transpose(1, 2)
        enc_out = self.encoder_proj(enc_out)

        # Build attention mask from lengths
        max_len = enc_out.shape[1]
        arange = torch.arange(max_len, device=enc_out.device)
        mask = (arange.unsqueeze(0) < enc_len.unsqueeze(1)).float()

        # Transformer encoder
        trans_out = self.transformer_encoder(
            encoder_states=enc_out, encoder_mask=mask.bool()
        )

        # Sigmoid head: ReLU -> Linear(192,192) -> ReLU -> Linear(192,4) -> Sigmoid
        h = F.relu(trans_out)
        h = self.first_hidden(h)
        h = F.relu(h)
        spk_logits = self.final_linear(h)
        preds = torch.sigmoid(spk_logits)

        # Mask padded frames
        preds = preds * mask.unsqueeze(-1)
        return preds


def load_nemo_model():
    """Load Sortformer from HuggingFace via NeMo."""
    from nemo.collections.asr.models import SortformerEncLabelModel

    print(f"Loading {MODEL_ID} from HuggingFace...")
    model = SortformerEncLabelModel.from_pretrained(MODEL_ID)
    model.eval()
    model.cpu()

    # Disable streaming mode for offline conversion
    if hasattr(model, 'streaming_mode') and model.streaming_mode:
        print("  Disabling streaming_mode for offline conversion")
        model.streaming_mode = False

    mel_bins = model.cfg.preprocessor.features
    print(f"  Mel features: {mel_bins}")

    return model


def verify_wrapper(nemo_model, wrapper):
    """Verify wrapper produces identical output to NeMo model."""
    print("\nVerifying wrapper matches NeMo model...")
    audio = torch.randn(1, 480000)  # 30s
    length = torch.tensor([480000])

    with torch.no_grad():
        # NeMo path
        nemo_preds = nemo_model.forward(
            audio_signal=audio, audio_signal_length=length
        )
        # Wrapper path: need mel features from NeMo preprocessor
        proc, proc_len = nemo_model.process_signal(audio, length)
        proc = proc[:, :, :proc_len.max()]
        wrapper_preds = wrapper(proc, proc_len)

    # Compare
    max_diff = (nemo_preds - wrapper_preds).abs().max().item()
    cos_sim = F.cosine_similarity(
        nemo_preds.flatten().unsqueeze(0),
        wrapper_preds.flatten().unsqueeze(0),
    ).item()

    print(f"  Max absolute diff: {max_diff:.2e}")
    print(f"  Cosine similarity: {cos_sim:.6f}")
    print(f"  Shapes: NeMo={nemo_preds.shape}, Wrapper={wrapper_preds.shape}")

    if max_diff > 1e-5:
        print("  WARNING: Outputs differ significantly!")
        return False
    print("  OK — wrapper matches NeMo model")
    return True


def export_mel_filterbank(nemo_model, output_path: Path):
    """Export the 128-bin mel filterbank matrix for Swift NeMoFBank."""
    print(f"\nExporting 128-bin mel filterbank to {output_path}...")
    import librosa
    cfg = nemo_model.cfg.preprocessor
    mel_fb = librosa.filters.mel(
        sr=cfg.sample_rate,
        n_fft=cfg.get('n_fft', 512),
        n_mels=cfg.features,
        fmin=cfg.get('lowfreq', 0),
        fmax=cfg.get('highfreq', None),
        norm='slaney',
    ).astype(np.float32)  # (128, 257)
    np.save(str(output_path), mel_fb)
    print(f"  Shape: {mel_fb.shape}, saved to {output_path}")


def trace_and_convert(
    wrapper, batch_size: int = 1, mel_frames: int = 3000,
    use_fp16: bool = True,
):
    """Trace wrapper and convert to CoreML."""
    # Disable MHA fast path (uses _native_multi_head_attention, not supported)
    torch.backends.mha.set_fastpath_enabled(False)

    example_mel = torch.randn(batch_size, MEL_FEATURES, mel_frames)
    example_len = torch.tensor([mel_frames] * batch_size)

    print(f"\nTracing with mel input shape ({batch_size}, {MEL_FEATURES}, {mel_frames})...")
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (example_mel, example_len))

    # Verify traced model
    with torch.no_grad():
        traced_out = traced(example_mel, example_len)
        eager_out = wrapper(example_mel, example_len)
        trace_diff = (traced_out - eager_out).abs().max().item()
        print(f"  Trace vs eager max diff: {trace_diff:.2e}")

    # Convert to CoreML with fixed shape for GPU/ANE dispatch.
    print(f"\nConverting to CoreML (batch={batch_size}, mel={mel_frames})...")
    fixed_mel = (batch_size, MEL_FEATURES, mel_frames)

    precision = ct.precision.FLOAT32 if not use_fp16 else ct.precision.FLOAT16
    print(f"  Compute precision: {precision}")

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="mel_features", shape=fixed_mel),
            ct.TensorType(
                name="mel_length", shape=(batch_size,), dtype=np.int32,
            ),
        ],
        outputs=[ct.TensorType(name="speaker_probs")],
        compute_precision=precision,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS15,
        convert_to="mlprogram",
    )

    return mlmodel


def save_model(mlmodel, output_path: Path):
    """Save CoreML model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output_path))
    # Check size
    size_mb = sum(
        f.stat().st_size for f in output_path.rglob("*") if f.is_file()
    ) / 1024 / 1024
    print(f"\nSaved to {output_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Sortformer to CoreML"
    )
    parser.add_argument(
        "--fp16", action="store_true",
        help="Use FP16 compute precision (experimental, may produce near-zero output)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4,
        help="Batch size for CoreML model (default: 4)",
    )
    parser.add_argument(
        "--mel-frames", type=int, default=1024,
        help="Fixed mel frame count — must cover window duration "
        "(1024 ≈ 10s, 1500 ≈ 15s, 3000 ≈ 30s, default: 1024)",
    )
    args = parser.parse_args()

    nemo_model = load_nemo_model()

    # Export 128-bin mel filterbank for Swift
    mel_fb_path = OUTPUT_DIR / "nemo_mel_filterbank_128.npy"
    export_mel_filterbank(nemo_model, mel_fb_path)

    # Create traceable wrapper
    wrapper = SortformerOfflineWrapper(nemo_model)
    wrapper.eval()

    # Verify wrapper matches NeMo
    if not verify_wrapper(nemo_model, wrapper):
        print("Wrapper verification failed, aborting.")
        return

    # Trace and convert (FP32 default — FP16 breaks Sortformer's transformer layers)
    mlmodel = trace_and_convert(
        wrapper, batch_size=args.batch_size, mel_frames=args.mel_frames,
        use_fp16=args.fp16,
    )

    # Save
    output_path = OUTPUT_DIR / OUTPUT_NAME
    save_model(mlmodel, output_path)

    print(f"\nDone! Model shape: batch={args.batch_size}, mel={args.mel_frames}")
    print("Next steps:")
    print("  1. Delete cached model: rm -rf Models/sortformer_4spk_v21.mlmodelc")
    print("  2. Rebuild CLI: cd Tools && xcodebuild ...")
    print("  3. Run eval to verify DER")


if __name__ == "__main__":
    main()
