#!/usr/bin/env python3
"""Export SSC-RS runtime assets from the official checkpoint.

Current subcommand:
    tools/sscrs_export.py --weights <weights_epoch_035.pth> --out <sscrs_weights.bin>

The binary weight format is little-endian and tightly packed:
    magic "SSCR" (4B) + uint32 version=1 + uint32 num_tensors
    for each tensor:
        uint32 name_len + UTF-8 name
        uint32 ndim + ndim * uint32 dims
        uint64 numel + numel * float32

Only floating-point tensors from checkpoint['model'] are exported (converted to
float32); non-floating entries such as num_batches_tracked are skipped. Keys
matching `sem_branch.*.spconv_layers.*` with ndim == 5 are permuted with
(4, 0, 1, 2, 3) to convert spconv1 layout to spconv2 layout. All other tensors,
including com_branch Conv3d weights, are written unchanged. State dict key names
are preserved.
"""

import argparse
import math
import struct
import sys
from pathlib import Path

MAGIC = b"SSCR"
VERSION = 1


def should_transpose_spconv(key: str, tensor) -> bool:
    return (
        key.startswith("sem_branch.")
        and ".spconv_layers." in key
        and tensor.ndim == 5
    )


def export_weights(weights_path: Path, out_path: Path) -> None:
    import numpy as np
    import torch

    checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"Checkpoint {weights_path} does not contain a 'model' state_dict")
    state_dict = checkpoint["model"]
    if not hasattr(state_dict, "items"):
        raise ValueError(f"checkpoint['model'] is not a mapping: {type(state_dict).__name__}")

    tensors = []
    skipped_non_float = 0
    skipped_non_tensor = 0
    transposed_names = []
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            skipped_non_tensor += 1
            continue
        if not value.is_floating_point():
            skipped_non_float += 1
            continue

        tensor = value.detach().to(device="cpu", dtype=torch.float32)
        if should_transpose_spconv(key, tensor):
            tensor = tensor.permute(4, 0, 1, 2, 3)
            transposed_names.append(key)
        tensor = tensor.contiguous()

        if not isinstance(key, str) or not key:
            raise ValueError(f"Invalid tensor name in checkpoint: {key!r}")
        name_bytes = key.encode("utf-8")
        shape = [int(d) for d in tensor.shape]
        if any(d < 0 or d > 0xFFFFFFFF for d in shape):
            raise ValueError(f"Tensor {key} has unsupported dims {shape}")
        numel = int(tensor.numel())
        if numel != math.prod(shape):
            raise ValueError(f"Tensor {key} numel/shape mismatch: {numel} vs {shape}")
        array = tensor.numpy()
        data = np.ascontiguousarray(array, dtype=np.dtype("<f4")).tobytes(order="C")
        if len(data) != numel * 4:
            raise ValueError(f"Tensor {key} byte size mismatch: {len(data)}")
        tensors.append((name_bytes, shape, numel, data))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(struct.pack("<4sII", MAGIC, VERSION, len(tensors)))
            for name_bytes, shape, numel, data in tensors:
                f.write(struct.pack("<I", len(name_bytes)))
                f.write(name_bytes)
                f.write(struct.pack("<I", len(shape)))
                if shape:
                    f.write(struct.pack(f"<{len(shape)}I", *shape))
                f.write(struct.pack("<Q", numel))
                f.write(data)
        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    print(
        f"Exported {len(tensors)} float tensors "
        f"({len(transposed_names)} transposed spconv 5D) to {out_path} "
        f"({out_path.stat().st_size} bytes; skipped {skipped_non_float} non-float, "
        f"{skipped_non_tensor} non-tensor entries)"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export SSC-RS runtime weights from the official checkpoint."
    )
    parser.add_argument(
        "--weights",
        required=True,
        type=Path,
        help="Path to the official weights_epoch_035.pth checkpoint",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output path for the binary weights file (e.g. sscrs_weights.bin)",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        export_weights(args.weights, args.out)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
