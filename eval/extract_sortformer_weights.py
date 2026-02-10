#!/usr/bin/env python3
"""Extract and inspect Sortformer model weights from .nemo archive.

Downloads the model from HuggingFace, extracts the PyTorch state dict,
and optionally converts to safetensors for inspection.

Usage:
    .venv_nemo/bin/python3 eval/extract_sortformer_weights.py
    .venv_nemo/bin/python3 eval/extract_sortformer_weights.py --save-safetensors
"""
import argparse
from pathlib import Path

import torch


MODEL_ID = "nvidia/diar_sortformer_4spk-v1"
OUTPUT_DIR = Path("Models")


def extract_weights(save_safetensors: bool = False):
    from nemo.collections.asr.models import SortformerEncLabelModel

    print(f"Loading {MODEL_ID} from HuggingFace...")
    model = SortformerEncLabelModel.from_pretrained(MODEL_ID)
    model.eval()

    state_dict = model.state_dict()

    # Print summary by component
    components = {}
    for key, tensor in state_dict.items():
        prefix = key.split(".")[0]
        if prefix not in components:
            components[prefix] = {"count": 0, "params": 0}
        components[prefix]["count"] += 1
        components[prefix]["params"] += tensor.numel()

    print(f"\nModel components ({len(state_dict)} tensors total):")
    print(f"{'Component':<30} {'Tensors':>8} {'Parameters':>12} {'Size (MB)':>10}")
    print("-" * 65)
    total_params = 0
    for comp, info in sorted(components.items()):
        size_mb = info["params"] * 4 / 1024 / 1024  # FP32
        print(f"{comp:<30} {info['count']:>8} {info['params']:>12,} {size_mb:>9.1f}")
        total_params += info["params"]
    print("-" * 65)
    total_mb = total_params * 4 / 1024 / 1024
    fp16_mb = total_params * 2 / 1024 / 1024
    print(f"{'TOTAL':<30} {len(state_dict):>8} {total_params:>12,} {total_mb:>9.1f}")
    print(f"  FP16 size: {fp16_mb:.1f} MB")

    # Print all tensor names and shapes
    print(f"\nAll tensor shapes:")
    for key in sorted(state_dict.keys()):
        t = state_dict[key]
        print(f"  {key}: {list(t.shape)} ({t.dtype})")

    if save_safetensors:
        from safetensors.torch import save_file

        output_path = OUTPUT_DIR / "sortformer_4spk_v1.safetensors"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # Convert to float32 for safetensors (some may be float16)
        clean_dict = {}
        for key, tensor in state_dict.items():
            clean_dict[key] = tensor.float().contiguous()

        save_file(clean_dict, str(output_path))
        print(f"\nSaved safetensors to {output_path}")
        print(f"  Size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Extract Sortformer weights"
    )
    parser.add_argument(
        "--save-safetensors", action="store_true",
        help="Save weights as safetensors file",
    )
    args = parser.parse_args()
    extract_weights(save_safetensors=args.save_safetensors)


if __name__ == "__main__":
    main()
