#!/usr/bin/env python3
"""Export SSC-RS runtime assets from the official checkpoint.

Usage:
    tools/export/sscrs_export.py --weights <weights_epoch_035.pth> --out <sscrs_weights.bin>
    tools/export/sscrs_export.py --weights <weights_epoch_035.pth> --onnx <dense_head.onnx>
    tools/export/sscrs_export.py --weights <weights_epoch_035.pth> \
        --out <sscrs_weights.bin> --onnx <dense_head.onnx>

`--out` writes the compact binary weights consumed by the C++ runtime. The
binary weight format is little-endian and tightly packed:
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

`--onnx` exports the dense head (CompletionBranch + BEVUNetv1) as a standard-ops
opset-17 ONNX graph with five float32 inputs (`occupancy`, `bev_dense`,
`sem_bev_0`, `sem_bev_1`, `sem_bev_2`) and one float32 output (`logits`,
shape [1, 20, 256, 256, 32] matching upstream `pred_semantic_1_1`).
"""

import argparse
import copy
import math
import struct
import sys
from pathlib import Path

MAGIC = b"SSCR"
VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[2]
SSCRS_REF_ROOT = REPO_ROOT / "external" / "sscrs_ref" / "SSC-RS"

DENSE_INPUT_SHAPES = (
    ("occupancy", (1, 1, 32, 256, 256)),
    ("bev_dense", (1, 32, 256, 256)),
    ("sem_bev_0", (1, 64, 128, 128)),
    ("sem_bev_1", (1, 128, 64, 64)),
    ("sem_bev_2", (1, 256, 32, 32)),
)
DENSE_OUTPUT_NAME = "logits"
DENSE_OUTPUT_SHAPE = (1, 20, 256, 256, 32)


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


def load_dense_model(weights_path: Path, torch):
    """Load upstream DSC with phase='test' and the checkpoint's dense weights."""
    if not SSCRS_REF_ROOT.is_dir():
        raise RuntimeError(f"Missing upstream SSC-RS checkout: {SSCRS_REF_ROOT}")
    if str(SSCRS_REF_ROOT) not in sys.path:
        sys.path.insert(0, str(SSCRS_REF_ROOT))
    from networks.dsc import DSC

    checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"Checkpoint {weights_path} does not contain a 'model' state_dict")
    if "config_dict" not in checkpoint or not isinstance(checkpoint["config_dict"], dict):
        raise ValueError(f"Checkpoint {weights_path} does not contain a 'config_dict'")

    cfg = copy.deepcopy(checkpoint["config_dict"])
    asset_dir = REPO_ROOT / "assets" / "sscrs_assets"
    cfg["DATASET"]["DATA_ROOT"] = str(
        asset_dir / "SemanticKITTI" / "dataset" / "sequences"
    )
    cfg["DATASET"]["CONFIG_FILE"] = str(SSCRS_REF_ROOT / "data" / "semantic_kitti.yaml")

    model = DSC(cfg, phase="test")
    state = checkpoint["model"]
    if not hasattr(state, "items"):
        raise ValueError(f"checkpoint['model'] is not a mapping: {type(state).__name__}")

    converted = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module."):]
        if (
            key.startswith("sem_branch.")
            and ".spconv_layers." in key
            and torch.is_tensor(value)
            and value.ndim == 5
        ):
            value = value.permute(4, 0, 1, 2, 3).contiguous()
        converted[key] = value

    missing, unexpected = model.load_state_dict(converted, strict=False)
    if missing:
        raise RuntimeError(f"missing model weights after load: {missing}")
    aux_prefixes = (
        "sem_branch.out2.",
        "sem_branch.out4.",
        "sem_branch.out8.",
        "com_branch.out2.",
        "com_branch.out4.",
        "com_branch.out8.",
    )
    bad_unexpected = [k for k in unexpected if not k.startswith(aux_prefixes)]
    if bad_unexpected:
        raise RuntimeError(f"unexpected non-auxiliary checkpoint keys: {bad_unexpected}")

    model.phase = "test"
    model.com_branch.phase = "test"
    model.eval()
    return model


class DenseHeadWrapper:
    """Thin ONNX-exportable wrapper mirroring the dense portion of DSC.forward."""

    @staticmethod
    def create(model, torch, nn):
        class _DenseHeadWrapper(nn.Module):
            def __init__(self, upstream_model):
                super().__init__()
                self.model = upstream_model

            def forward(self, occupancy, bev_dense, sem_bev_0, sem_bev_1, sem_bev_2):
                # Wrapper occupancy is [1, 1, 32, 256, 256] (z, y, x); upstream
                # after permute(0, 3, 2, 1) has [B, 32, 256, 256].
                occupancy_tensor = occupancy.squeeze(1)
                sc_out = self.model.com_branch(
                    {"vw_dense": occupancy_tensor.unsqueeze(1)}, None
                )
                inputs = torch.cat([occupancy_tensor, bev_dense], dim=1)
                x = self.model.bev_model(
                    inputs,
                    [sem_bev_0, sem_bev_1, sem_bev_2],
                    sc_out["mss_bev_dense"],
                )
                new_shape = [1, 20, 32, x.shape[-2], x.shape[-1]]
                x = x.view(new_shape).permute(0, 1, 4, 3, 2)
                return x

        return _DenseHeadWrapper(model)


def export_dense_onnx(weights_path: Path, onnx_path: Path) -> None:
    import torch
    import torch.nn as nn

    model = load_dense_model(weights_path, torch)
    wrapper = DenseHeadWrapper.create(model, torch, nn)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper.to(device).eval()

    dummy_inputs = tuple(
        torch.zeros(shape, dtype=torch.float32, device=device)
        for _, shape in DENSE_INPUT_SHAPES
    )
    input_names = [name for name, _ in DENSE_INPUT_SHAPES]
    with torch.no_grad():
        reference = wrapper(*dummy_inputs)
        if tuple(reference.shape) != DENSE_OUTPUT_SHAPE:
            raise RuntimeError(
                f"DenseHead output shape {tuple(reference.shape)} != {DENSE_OUTPUT_SHAPE}"
            )
        del reference

        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = onnx_path.with_name(onnx_path.name + ".tmp")
        try:
            torch.onnx.export(
                wrapper,
                dummy_inputs,
                str(tmp_path),
                input_names=input_names,
                output_names=[DENSE_OUTPUT_NAME],
                opset_version=17,
                dynamic_axes=None,
                do_constant_folding=True,
                dynamo=False,
            )
            if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                raise RuntimeError(f"ONNX export produced no output at {tmp_path}")
            tmp_path.replace(onnx_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    print(
        f"Exported DenseHead ONNX to {onnx_path} "
        f"({onnx_path.stat().st_size} bytes; opset=17, inputs={input_names}, "
        f"output={DENSE_OUTPUT_NAME} {list(DENSE_OUTPUT_SHAPE)})"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export SSC-RS runtime weights and ONNX from the official checkpoint."
    )
    parser.add_argument(
        "--weights",
        required=True,
        type=Path,
        help="Path to the official weights_epoch_035.pth checkpoint",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for the binary weights file (e.g. sscrs_weights.bin)",
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=None,
        help="Output path for the DenseHead ONNX model (e.g. dense_head.onnx)",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.out is None and args.onnx is None:
        parser.error("at least one of --out or --onnx is required")
    try:
        if args.out is not None:
            export_weights(args.weights, args.out)
        if args.onnx is not None:
            export_dense_onnx(args.weights, args.onnx)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
