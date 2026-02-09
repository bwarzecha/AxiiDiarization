"""
Convert PyTorch .npz weights to .safetensors for mlx-swift.

Usage:
    python convert_weights.py

Reads from the reference data directory and writes to Models/.
"""
import numpy as np
from safetensors.numpy import save_file
from pathlib import Path

REFERENCE_DIR = Path("/Users/bartosz/dev/diarization-model/poc/003_mlx_embeddings/reference_data")
OUTPUT_DIR = Path(__file__).parent / "Models"


def convert_embedding_weights():
    """Convert ResNet34 embedding weights."""
    npz_path = REFERENCE_DIR / "weights.npz"
    data = np.load(npz_path)
    tensors = {}

    for key in data.files:
        val = data[key]

        if "num_batches_tracked" in key:
            continue

        mlx_key = key.replace("resnet.", "")

        # Conv2d: PyTorch (out, in, kH, kW) -> MLX NHWC (out, kH, kW, in)
        if "conv" in key and "weight" in key and val.ndim == 4:
            val = np.transpose(val, (0, 2, 3, 1))

        # Shortcut conv/bn remapping
        if ".shortcut.0." in mlx_key:
            mlx_key = mlx_key.replace(".shortcut.0.", ".shortcut_conv.")
            if val.ndim == 4:
                val = np.transpose(val, (0, 2, 3, 1))
        elif ".shortcut.1." in mlx_key:
            mlx_key = mlx_key.replace(".shortcut.1.", ".shortcut_bn.")

        tensors[mlx_key] = val.astype(np.float32)

    out_path = OUTPUT_DIR / "wespeaker_resnet34.safetensors"
    save_file(tensors, str(out_path))
    print(f"Saved {len(tensors)} tensors to {out_path}")
    for k, v in sorted(tensors.items()):
        print(f"  {k}: {v.shape} {v.dtype}")


def convert_segmentation_weights():
    """Convert PyanNet segmentation weights."""
    npz_path = REFERENCE_DIR / "segmentation_weights.npz"
    data = np.load(npz_path)
    tensors = {}
    hh_biases = {}

    for key in data.files:
        val = data[key]
        mlx_key = key

        # SincNet filterbank params
        if key == "sincnet.conv1d.0.filterbank.low_hz_":
            tensors["sincnet.sincfb.low_hz_"] = val.astype(np.float32)
            continue
        elif key == "sincnet.conv1d.0.filterbank.band_hz_":
            tensors["sincnet.sincfb.band_hz_"] = val.astype(np.float32)
            continue
        elif "filterbank.window_" in key or "filterbank.n_" in key:
            continue

        # InstanceNorm remapping
        if key.startswith("sincnet.wav_norm1d."):
            mlx_key = key.replace("sincnet.wav_norm1d.", "sincnet.wav_norm.")
        elif key.startswith("sincnet.norm1d.0."):
            mlx_key = key.replace("sincnet.norm1d.0.", "sincnet.norm0.")
        elif key.startswith("sincnet.norm1d.1."):
            mlx_key = key.replace("sincnet.norm1d.1.", "sincnet.norm1.")
        elif key.startswith("sincnet.norm1d.2."):
            mlx_key = key.replace("sincnet.norm1d.2.", "sincnet.norm2.")

        # Conv1d: PyTorch (out, in, kW) -> MLX (out, kW, in)
        elif key.startswith("sincnet.conv1d.1."):
            mlx_key = key.replace("sincnet.conv1d.1.", "sincnet.conv1.")
            if "weight" in key and val.ndim == 3:
                val = np.transpose(val, (0, 2, 1))
        elif key.startswith("sincnet.conv1d.2."):
            mlx_key = key.replace("sincnet.conv1d.2.", "sincnet.conv2.")
            if "weight" in key and val.ndim == 3:
                val = np.transpose(val, (0, 2, 1))

        # LSTM weights
        elif key.startswith("lstm."):
            result = _convert_lstm_key(key, val)
            if result is None:
                # Collect hh biases for later merging
                if "bias_hh_l" in key:
                    parts = key.split(".")
                    name = parts[1]
                    is_reverse = name.endswith("_reverse")
                    if is_reverse:
                        name = name[: -len("_reverse")]
                    layer = int(name[len("bias_hh_l") :])
                    direction = "bwd_lstms" if is_reverse else "fwd_lstms"
                    target = f"lstm.{direction}.{layer}.bias"
                    hh_biases[target] = val.astype(np.float32)
                continue
            mlx_key, val = result

        # Linear layers
        elif key.startswith("linear.0."):
            mlx_key = key.replace("linear.0.", "linear0.")
        elif key.startswith("linear.1."):
            mlx_key = key.replace("linear.1.", "linear1.")

        tensors[mlx_key] = val.astype(np.float32)

    # Merge hh biases into ih biases
    for target_key, hh_bias in hh_biases.items():
        if target_key in tensors:
            tensors[target_key] = tensors[target_key] + hh_bias

    out_path = OUTPUT_DIR / "segmentation_pyannet.safetensors"
    save_file(tensors, str(out_path))
    print(f"Saved {len(tensors)} tensors to {out_path}")
    for k, v in sorted(tensors.items()):
        print(f"  {k}: {v.shape} {v.dtype}")


def _convert_lstm_key(key: str, val: np.ndarray):
    """Convert PyTorch LSTM key to MLX BiLSTMStack key."""
    parts = key.split(".")
    if len(parts) != 2:
        return None

    name = parts[1]
    is_reverse = name.endswith("_reverse")
    if is_reverse:
        name = name[: -len("_reverse")]

    direction = "bwd_lstms" if is_reverse else "fwd_lstms"

    if name.startswith("weight_ih_l"):
        layer = int(name[len("weight_ih_l") :])
        return f"lstm.{direction}.{layer}.Wx", val.astype(np.float32)
    elif name.startswith("weight_hh_l"):
        layer = int(name[len("weight_hh_l") :])
        return f"lstm.{direction}.{layer}.Wh", val.astype(np.float32)
    elif name.startswith("bias_ih_l"):
        layer = int(name[len("bias_ih_l") :])
        return f"lstm.{direction}.{layer}.bias", val.astype(np.float32)
    elif name.startswith("bias_hh_l"):
        return None

    return None


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Converting embedding weights...")
    convert_embedding_weights()
    print()
    print("Converting segmentation weights...")
    convert_segmentation_weights()
    print("\nDone!")
