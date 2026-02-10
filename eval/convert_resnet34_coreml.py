#!/usr/bin/env python3
"""Convert WeSpeaker ResNet34 speaker embedding model to CoreML .mlpackage.

Self-contained PyTorch model definition (no pyannote dependency).
Mel extraction is handled in Swift (FBank.swift).

Usage:
    .venv/bin/python3 eval/convert_resnet34_coreml.py
    .venv/bin/python3 eval/convert_resnet34_coreml.py --mel-frames 500
"""
import argparse
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS_PATH = Path(
    "/Users/bartosz/dev/diarization-model/poc/003_mlx_embeddings/"
    "reference_data/weights.npz"
)
OUTPUT_DIR = Path("Models")
OUTPUT_NAME = "wespeaker_resnet34.mlpackage"

MEL_BINS = 80
EMBED_DIM = 256
M_CHANNELS = 32


# ---------------------------------------------------------------------------
# PyTorch model definition (matches pyannote/wespeaker ResNet34 exactly)
# ---------------------------------------------------------------------------

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes, planes, kernel_size=1, stride=stride, bias=False,
                ),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet34Embedding(nn.Module):
    """WeSpeaker ResNet34 with masked TSTP pooling for CoreML tracing.

    Input:  fbank_features (1, 80, T) + mel_length (1,)
    Output: embedding (1, 256)
    """

    def __init__(self):
        super().__init__()
        self.in_planes = M_CHANNELS

        self.conv1 = nn.Conv2d(1, M_CHANNELS, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(M_CHANNELS)
        self.layer1 = self._make_layer(M_CHANNELS, 3, stride=1)
        self.layer2 = self._make_layer(M_CHANNELS * 2, 4, stride=2)
        self.layer3 = self._make_layer(M_CHANNELS * 4, 6, stride=2)
        self.layer4 = self._make_layer(M_CHANNELS * 8, 3, stride=2)

        stats_dim = (MEL_BINS // 8) * M_CHANNELS * 8  # 10 * 256 = 2560
        self.seg_1 = nn.Linear(stats_dim * 2, EMBED_DIM)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _post_conv_time(self, n: torch.Tensor) -> torch.Tensor:
        """Compute time dimension after 3 stride-2 conv layers."""
        n = (n - 1) // 2 + 1  # layer2
        n = (n - 1) // 2 + 1  # layer3
        n = (n - 1) // 2 + 1  # layer4
        return n

    def forward(self, fbank_features: torch.Tensor, mel_length: torch.Tensor):
        """Forward pass.

        Args:
            fbank_features: (1, 80, T) mel spectrogram (feature-major)
            mel_length: (1,) number of valid mel frames
        """
        # (1, 80, T) -> (1, 1, 80, T) NCHW
        x = fbank_features.unsqueeze(1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        # x: (1, 256, 10, T/8) in NCHW

        # Reshape for pooling: (1, 2560, time_out)
        time_out = x.shape[3]
        x = x.reshape(1, -1, time_out)

        # Compute valid output time from mel_length
        time_out_len = self._post_conv_time(mel_length)

        # Build binary mask: (1, 1, time_out)
        time_idx = torch.arange(time_out, device=x.device)
        mask = (time_idx < time_out_len).float()
        mask = mask.unsqueeze(0).unsqueeze(0)

        # Masked statistics pooling (pyannote _pool formula)
        v1 = mask.sum(dim=2) + 1e-8
        mean = (x * mask).sum(dim=2) / v1
        dx2 = (x - mean.unsqueeze(2)) ** 2
        v2 = (mask ** 2).sum(dim=2)
        var = (dx2 * mask).sum(dim=2) / (v1 - v2 / v1 + 1e-8)
        std = torch.sqrt(var)
        stats = torch.cat([mean, std], dim=1)  # (1, 5120)

        return self.seg_1(stats)  # (1, 256)


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def load_weights(model: ResNet34Embedding, npz_path: Path):
    """Load weights from .npz (same source as convert_weights.py)."""
    data = np.load(npz_path)
    state_dict = {}

    for key in data.files:
        val = data[key]
        if "num_batches_tracked" in key:
            continue

        # Strip "resnet." prefix
        new_key = key.replace("resnet.", "")

        # Remap shortcut sequential indices
        new_key = new_key.replace(".shortcut.0.", ".shortcut.0.")
        new_key = new_key.replace(".shortcut.1.", ".shortcut.1.")

        state_dict[new_key] = torch.from_numpy(val.astype(np.float32))

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  WARNING: Missing keys: {missing}")
    if unexpected:
        print(f"  WARNING: Unexpected keys: {unexpected}")
    print(f"  Loaded {len(state_dict)} tensors from {npz_path.name}")


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def verify_model(model: ResNet34Embedding, mel_frames: int):
    """Sanity check: run model on random input."""
    print("\nVerifying model on random input...")
    fbank = torch.randn(1, MEL_BINS, mel_frames)
    length = torch.tensor([mel_frames])

    with torch.no_grad():
        emb = model(fbank, length)

    print(f"  Input shape:  (1, {MEL_BINS}, {mel_frames})")
    print(f"  Output shape: {tuple(emb.shape)}")
    norm = emb.norm().item()
    print(f"  Output L2 norm: {norm:.4f}")
    print(f"  First 5 values: {emb[0, :5].tolist()}")
    return emb


def trace_and_convert(model: ResNet34Embedding, mel_frames: int):
    """Trace model and convert to CoreML."""
    example_fbank = torch.randn(1, MEL_BINS, mel_frames)
    example_len = torch.tensor([mel_frames])

    print(f"\nTracing with input shape (1, {MEL_BINS}, {mel_frames})...")
    with torch.no_grad():
        traced = torch.jit.trace(model, (example_fbank, example_len))

    # Verify traced matches eager
    with torch.no_grad():
        traced_out = traced(example_fbank, example_len)
        eager_out = model(example_fbank, example_len)
        max_diff = (traced_out - eager_out).abs().max().item()
        print(f"  Trace vs eager max diff: {max_diff:.2e}")
        if max_diff > 1e-5:
            print("  WARNING: Trace differs from eager!")

    # Also verify with shorter input (masking path)
    short_len = mel_frames // 2
    short_length = torch.tensor([short_len])
    with torch.no_grad():
        traced_short = traced(example_fbank, short_length)
        eager_short = model(example_fbank, short_length)
        short_diff = (traced_short - eager_short).abs().max().item()
        print(f"  Trace vs eager (short mel_length={short_len}): {short_diff:.2e}")

    print(f"\nConverting to CoreML (fixed shape {mel_frames})...")
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(
                name="fbank_features", shape=(1, MEL_BINS, mel_frames),
            ),
            ct.TensorType(name="mel_length", shape=(1,), dtype=np.int32),
        ],
        outputs=[ct.TensorType(name="embedding")],
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS15,
        convert_to="mlprogram",
    )
    return mlmodel


def verify_coreml(mlmodel, model: ResNet34Embedding, mel_frames: int):
    """Verify CoreML output matches PyTorch."""
    print("\nVerifying CoreML vs PyTorch...")
    fbank = torch.randn(1, MEL_BINS, mel_frames)
    length = torch.tensor([mel_frames])

    with torch.no_grad():
        pt_out = model(fbank, length).numpy().flatten()

    coreml_input = {
        "fbank_features": fbank.numpy(),
        "mel_length": np.array([mel_frames], dtype=np.int32),
    }
    coreml_out = mlmodel.predict(coreml_input)["embedding"].flatten()

    max_diff = np.abs(pt_out - coreml_out).max()
    cos_sim = np.dot(pt_out, coreml_out) / (
        np.linalg.norm(pt_out) * np.linalg.norm(coreml_out) + 1e-8
    )
    print(f"  Max absolute diff: {max_diff:.2e}")
    print(f"  Cosine similarity: {cos_sim:.6f}")

    if cos_sim < 0.999:
        print("  WARNING: Low cosine similarity!")
        return False
    print("  OK — CoreML matches PyTorch")
    return True


def save_model(mlmodel, output_path: Path):
    """Save CoreML model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output_path))
    size_mb = sum(
        f.stat().st_size for f in output_path.rglob("*") if f.is_file()
    ) / 1024 / 1024
    print(f"\nSaved to {output_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert WeSpeaker ResNet34 to CoreML",
    )
    parser.add_argument(
        "--mel-frames", type=int, default=300,
        help="Fixed mel frame count (default: 300 = ~3s of audio)",
    )
    parser.add_argument(
        "--weights", type=str, default=str(WEIGHTS_PATH),
        help="Path to PyTorch .npz weights",
    )
    args = parser.parse_args()

    print(f"Loading weights from {args.weights}...")
    model = ResNet34Embedding()
    load_weights(model, Path(args.weights))
    model.eval()

    verify_model(model, args.mel_frames)

    mlmodel = trace_and_convert(model, args.mel_frames)

    if not verify_coreml(mlmodel, model, args.mel_frames):
        print("CoreML verification failed, aborting.")
        return

    output_path = OUTPUT_DIR / OUTPUT_NAME
    save_model(mlmodel, output_path)
    print("\nDone! Next: build and test with DiarCLI embed command.")


if __name__ == "__main__":
    main()
