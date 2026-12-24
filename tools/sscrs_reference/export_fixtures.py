#!/usr/bin/env python3
"""Export SSC-RS golden fixtures for frames 000000-000002 and op tests.

Run with the reference venv:
    external/sscrs_ref/venv/bin/python tools/sscrs_reference/export_fixtures.py

Outputs are written to assets/sscrs_assets/fixtures/ (gitignored).
"""

import copy
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_DIR = REPO_ROOT / "external" / "sscrs_ref"
SSCRS_ROOT = REF_DIR / "SSC-RS"
ASSET_DIR = REPO_ROOT / "assets" / "sscrs_assets"
FIXTURES_DIR = ASSET_DIR / "fixtures"
WEIGHTS_PATH = ASSET_DIR / "weights" / "weights_epoch_035.pth"
DATA_ROOT = ASSET_DIR / "SemanticKITTI" / "dataset" / "sequences"
CONFIG_FILE = SSCRS_ROOT / "data" / "semantic-kitti.yaml"

FRAMES = ("000000", "000001", "000002")
DTYPE_NUMPY = {"float32": "<f4", "int32": "<i4", "uint8": "u1"}

# Make the upstream checkout importable without changing upstream code.
if str(SSCRS_ROOT) not in sys.path:
    sys.path.insert(0, str(SSCRS_ROOT))

from datasets.semantic_kitti import SemanticKitti  # noqa: E402
from networks.dsc import DSC  # noqa: E402
from utils.metrics import iouEval  # noqa: E402


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_bin(path, array, dtype):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.ascontiguousarray(array, dtype=np.dtype(DTYPE_NUMPY[dtype]))
    out.tofile(path)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.write("\n")


def load_reference_model():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by upstream SSC-RS preprocessing")
    ckpt = torch.load(str(WEIGHTS_PATH), map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ckpt["config_dict"])
    cfg["DATASET"]["DATA_ROOT"] = str(DATA_ROOT)
    cfg["DATASET"]["CONFIG_FILE"] = str(CONFIG_FILE)

    model = DSC(cfg, phase="test")
    state = ckpt["model"]
    converted = {}
    transposed_k1 = []
    transposed_k3 = []
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module."):]
        if (
            key.startswith("sem_branch.")
            and ".spconv_layers." in key
            and value.ndim == 5
        ):
            if tuple(value.shape[:3]) == (1, 1, 1):
                # spconv 2.3.8's conv1x1 fast path computes
                # features @ weight.view(in_channels, out_channels), which is
                # not x @ W^T with canonical KRSC weights. Store k=1 weights
                # with permute(3,0,1,2,4) (B) so the fast path reproduces the
                # standard cross-correlation x @ W^T for the checkpoint weight.
                if value.shape[3] != value.shape[4]:
                    raise RuntimeError(
                        f"non-square k=1 spconv weight {key} "
                        f"{tuple(value.shape)} is incompatible with the "
                        "spconv2 conv1x1 fast-path compensation"
                    )
                value = value.permute(3, 0, 1, 2, 4).contiguous()
                transposed_k1.append(key)
            else:
                # k=3: spconv1 [kD,kH,kW,Cin,Cout] -> spconv2 KRSC layout
                # [Cout,kD,kH,kW,Cin] (A).
                value = value.permute(4, 0, 1, 2, 3).contiguous()
                transposed_k3.append(key)
        converted[key] = value

    missing, unexpected = model.load_state_dict(converted, strict=False)
    if missing:
        raise RuntimeError(f"missing model weights after load: {missing}")
    aux_prefixes = ("sem_branch.out2.", "sem_branch.out4.", "sem_branch.out8.",
                    "com_branch.out2.", "com_branch.out4.", "com_branch.out8.")
    bad_unexpected = [k for k in unexpected if not k.startswith(aux_prefixes)]
    if bad_unexpected:
        raise RuntimeError(f"unexpected non-auxiliary checkpoint keys: {bad_unexpected}")
    print(
        f"Loaded reference model: transposed {len(transposed_k1)} k=1 (B) and "
        f"{len(transposed_k3)} k=3 (A) 5D spconv weights, {len(missing)} missing, "
        f"{len(unexpected)} unexpected training-only aux keys"
    )
    return model, cfg


def voxelize_points(points_np, lims, sizes, device):
    """Rasterize filtered points with the same CUDA quantitize ops as preprocess."""
    occ = np.zeros(tuple(int(s) for s in sizes), dtype=np.uint8)
    pts = torch.from_numpy(
        np.ascontiguousarray(points_np, dtype=np.float32)
    ).to(device)
    idxs = []
    for axis in range(3):
        lim_min = float(lims[axis][0])
        lim_max = float(lims[axis][1])
        size = int(sizes[axis])
        idx = (pts[:, axis] - lim_min) / (lim_max - lim_min) * torch.tensor(
            float(size), device=device
        )
        idx = torch.floor(idx).to(torch.int64)
        idx = torch.clamp(idx, 0, size - 1)
        idxs.append(idx.cpu().numpy())
    occ[idxs[0], idxs[1], idxs[2]] = 1
    return occ


def quantize_bxyz(points_t, lims, sizes, scale, device):
    """Reference per-point [b,x,y,z] quantization matching upstream preprocess."""
    sizes_t = torch.tensor(sizes, dtype=torch.float32, device=device)
    idxs = []
    for axis in range(3):
        lim_min = float(lims[axis][0])
        lim_max = float(lims[axis][1])
        size = sizes_t[axis] // scale
        idx = (points_t[:, axis] - lim_min) / (lim_max - lim_min) * size.float()
        idxs.append(idx.type(torch.int64))
    zeros = torch.zeros_like(idxs[0])
    return torch.stack([zeros, idxs[0], idxs[1], idxs[2]], dim=-1)


def compute_reference_miou(pred_argmax, target_labels):
    evaluator = iouEval(20, [])
    pred = pred_argmax.reshape(-1).astype(np.int64)
    target = target_labels.reshape(-1).astype(np.int64)
    mask = target != 255
    evaluator.addBatch(pred[mask], target[mask])
    _, iou = evaluator.getIoU()
    miou = float(iou[1:].mean())
    if not math.isfinite(miou):
        raise RuntimeError(f"non-finite reference mIoU: {miou}")
    return miou


def export_frame(model, cfg, dataset, frame_index, frame):
    print(f"Exporting frame_{frame} ...")
    raw, idx = dataset[frame_index]
    if idx != frame_index:
        raise RuntimeError(f"dataset returned index {idx}, expected {frame_index}")

    # Upstream SemanticKitti already applied get_mask(points, lims). Also exclude
    # any non-finite rows explicitly (Ruling 2).
    raw = dict(raw)
    points_t = raw["points"].to(torch.float32)
    finite_mask = torch.isfinite(points_t).all(dim=1)
    if not bool(finite_mask.all()):
        dropped = int((~finite_mask).sum().item())
        print(f"  dropping {dropped} non-finite points")
        points_t = points_t[finite_mask].contiguous()
        if "points_label" in raw:
            raw["points_label"] = raw["points_label"][finite_mask].contiguous()
    raw["points"] = points_t
    points_np = points_t.cpu().numpy().astype(np.float32, copy=False)
    points_np = np.ascontiguousarray(points_np)

    lims = cfg["DATASET"]["LIMS"]
    sizes = cfg["DATASET"]["SIZES"]
    if not np.isfinite(points_np[:, :3]).all():
        raise RuntimeError("non-finite point survived filtering")
    device = torch.device("cuda")
    occ = voxelize_points(points_np, lims, sizes, device)
    num_points = int(points_np.shape[0])
    example = {}
    for key, value in raw.items():
        if key == "occupancy":
            # Volatile input: replaced by deployment-equivalent raw rasterization.
            continue
        if key in ("points", "points_label"):
            example[key] = [value.to(device)]
        else:
            example[key] = value.unsqueeze(0).to(device)
    occupancy_example = (
        torch.from_numpy(occ.astype(np.float32)).unsqueeze(0).to(device)
    )
    example["occupancy"] = occupancy_example

    captured = {}
    bev_projection_calls = []

    def preprocess_hook(_module, _inputs, output):
        vw_feature, coord_ind, full_coord, info = output
        captured["vfe_features"] = (
            vw_feature.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
        )
        captured["vfe_coords"] = np.ascontiguousarray(
            coord_ind[:, 1:].detach().cpu().numpy().astype(np.int32, copy=True)
        )
        captured["full_coord"] = np.ascontiguousarray(
            full_coord.detach().cpu().numpy().astype(np.int32, copy=True)
        )
        captured["scale_bxyz"] = {}
        for scale in (2, 4, 8):
            bxyz = info[scale]["bxyz_indx"]
            captured["scale_bxyz"][scale] = np.ascontiguousarray(
                bxyz.detach().cpu().numpy().astype(np.int32, copy=True)
            )

    def sem_branch_hook(_module, _inputs, output):
        captured["sem_bev"] = [
            t.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
            for t in output["mss_bev_dense"]
        ]

    def com_branch_pre_hook(_module, args):
        occupancy_input = args[0]["vw_dense"]
        captured["occupancy_input"] = (
            occupancy_input.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
        )

    orig_bev_projection = model.sem_branch.bev_projection

    def wrapped_bev_projection(*args, **kwargs):
        result = orig_bev_projection(*args, **kwargs)
        bev_projection_calls.append(
            result.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
        )
        return result

    handles = [
        model.preprocess.register_forward_hook(preprocess_hook),
        model.sem_branch.register_forward_hook(sem_branch_hook),
        model.com_branch.register_forward_pre_hook(com_branch_pre_hook),
    ]
    model.sem_branch.bev_projection = wrapped_bev_projection
    try:
        with torch.no_grad():
            scores = model(example)
    finally:
        del model.sem_branch.bev_projection  # restore class method
        for handle in handles:
            handle.remove()

    if len(bev_projection_calls) != 4:
        raise RuntimeError(f"expected 4 bev_projection calls, got {len(bev_projection_calls)}")
    if len(captured["sem_bev"]) != 3:
        raise RuntimeError("sem_branch hook did not capture 3 mss_bev_dense tensors")

    bev_dense = bev_projection_calls[0]
    sem_bev = captured["sem_bev"]
    expected_shapes = (
        (bev_dense, (1, 32, 256, 256), "bev_dense"),
        (sem_bev[0], (1, 64, 128, 128), "sem_bev_0"),
        (sem_bev[1], (1, 128, 64, 64), "sem_bev_1"),
        (sem_bev[2], (1, 256, 32, 32), "sem_bev_2"),
    )
    for arr, shape, name in expected_shapes:
        if tuple(arr.shape) != shape:
            raise RuntimeError(f"{name} shape {arr.shape}, expected {shape}")
    for i in range(3):
        if not np.array_equal(sem_bev[i], bev_projection_calls[i + 1]):
            raise RuntimeError(f"sem_bev_{i} differs from bev_projection call {i + 1}")

    vfe_features = captured["vfe_features"]
    vfe_coords = captured["vfe_coords"]
    if vfe_features.ndim != 2 or vfe_features.shape[1] != 32:
        raise RuntimeError(f"unexpected vfe_features shape {vfe_features.shape}")
    if vfe_coords.shape != (vfe_features.shape[0], 3):
        raise RuntimeError(f"unexpected vfe_coords shape {vfe_coords.shape}")
    coord_list = [tuple(int(v) for v in row) for row in vfe_coords]
    if any(coord_list[i] >= coord_list[i + 1] for i in range(len(coord_list) - 1)):
        raise RuntimeError("vfe_coords are not lexicographically sorted unique")
    occ_coords = np.argwhere(occ != 0).astype(np.int32)
    if not np.array_equal(vfe_coords, occ_coords):
        raise RuntimeError(
            "vfe_coords do not match nonzero occupancy_voxelized voxels "
            f"(vfe={vfe_coords.shape[0]}, occ={occ_coords.shape[0]})"
        )

    full_coord = captured["full_coord"]
    if full_coord.shape != (num_points,):
        raise RuntimeError(
            f"unexpected full_coord shape {full_coord.shape}, expected ({num_points},)"
        )
    if num_points > 0 and (
        int(full_coord.min()) < 0 or int(full_coord.max()) >= vfe_coords.shape[0]
    ):
        raise RuntimeError("full_coord values out of vfe_coords range")
    points_device = points_t.to(device)
    scale1_bxyz = quantize_bxyz(points_device, lims, sizes, 1, device)
    scale1_unique, scale1_inverse = torch.unique(
        scale1_bxyz, return_inverse=True, dim=0
    )
    scale1_unique_np = np.ascontiguousarray(
        scale1_unique.detach().cpu().numpy().astype(np.int32, copy=True)
    )
    scale1_inverse_np = np.ascontiguousarray(
        scale1_inverse.detach().cpu().numpy().astype(np.int32, copy=True)
    )
    if not np.array_equal(scale1_unique_np[:, 1:], vfe_coords):
        raise RuntimeError("recomputed scale-1 unique coords differ from vfe_coords")
    if not np.array_equal(scale1_inverse_np, full_coord):
        raise RuntimeError("captured full_coord differs from recomputed scale-1 inverse")

    scale_bxyz = {}
    for scale in (2, 4, 8):
        arr = captured["scale_bxyz"][scale]
        if arr.shape != (num_points, 4):
            raise RuntimeError(
                f"unexpected scale_bxyz_{scale} shape {arr.shape}, "
                f"expected ({num_points}, 4)"
            )
        if not np.all(arr[:, 0] == 0):
            raise RuntimeError(f"scale_bxyz_{scale} batch column is not all zero")
        expected_limits = (
            int(sizes[0]) // scale,
            int(sizes[1]) // scale,
            int(sizes[2]) // scale,
        )
        for axis, limit in enumerate(expected_limits):
            col = arr[:, axis + 1]
            if int(col.min()) < 0 or int(col.max()) >= limit:
                raise RuntimeError(
                    f"scale_bxyz_{scale} axis {axis} out of range [0,{limit})"
                )
        ref_bxyz = quantize_bxyz(points_device, lims, sizes, scale, device)
        ref_np = np.ascontiguousarray(
            ref_bxyz.detach().cpu().numpy().astype(np.int32, copy=True)
        )
        if not np.array_equal(ref_np, arr):
            raise RuntimeError(
                f"captured scale_bxyz_{scale} differs from recomputed quantization"
            )
        scale_bxyz[scale] = arr

    occupancy_input = captured["occupancy_input"]
    expected_occ_input = np.ascontiguousarray(
        np.transpose(occ.astype(np.float32)[None, None, :, :, :], (0, 1, 4, 3, 2))
    )
    if occupancy_input.shape != (1, 1, 32, 256, 256):
        raise RuntimeError(f"unexpected occupancy_input shape {occupancy_input.shape}")
    if not np.array_equal(occupancy_input, expected_occ_input):
        raise RuntimeError("occupancy_input does not match permuted 0/1 occupancy")

    logits = scores["pred_semantic_1_1"]
    if tuple(logits.shape) != (1, 20, 256, 256, 32):
        raise RuntimeError(f"unexpected logits shape {tuple(logits.shape)}")
    pred_argmax = (
        torch.argmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    )
    target = model.get_target(example)["1_1"]
    target_np = target[0].detach().cpu().numpy()
    target_labels = np.ascontiguousarray(target_np.astype(np.uint8))
    if target_labels.shape != (256, 256, 32) or pred_argmax.shape != (256, 256, 32):
        raise RuntimeError("unexpected pred/target shape")
    if not np.all((pred_argmax <= 19)):
        raise RuntimeError("pred_argmax outside 0..19")
    if not np.all((target_labels <= 19) | (target_labels == 255)):
        raise RuntimeError("target_labels outside 0..19/255")

    reference_miou = compute_reference_miou(pred_argmax, target_labels)

    frame_dir = FIXTURES_DIR / f"frame_{frame}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    dense_dir = frame_dir / "dense_inputs"

    save_bin(frame_dir / "points.bin", points_np, "float32")
    save_bin(frame_dir / "occupancy_voxelized.bin", occ, "uint8")
    save_bin(frame_dir / "vfe_features.bin", vfe_features, "float32")
    save_bin(frame_dir / "vfe_coords.bin", vfe_coords, "int32")
    save_bin(frame_dir / "full_coord.bin", full_coord, "int32")
    for scale in (2, 4, 8):
        save_bin(frame_dir / f"scale_bxyz_{scale}.bin", scale_bxyz[scale], "int32")
    save_bin(frame_dir / "bev_dense.bin", bev_dense, "float32")
    for i, arr in enumerate(sem_bev):
        save_bin(frame_dir / f"sem_bev_{i}.bin", arr, "float32")
    save_bin(frame_dir / "pred_argmax.bin", pred_argmax, "uint8")
    save_bin(frame_dir / "target_labels.bin", target_labels, "uint8")

    save_bin(dense_dir / "occupancy_input.bin", occupancy_input, "float32")
    save_bin(dense_dir / "bev_dense_input.bin", bev_dense, "float32")
    for i, arr in enumerate(sem_bev):
        save_bin(dense_dir / f"sem_bev_{i}_input.bin", arr, "float32")

    shapes = {
        "points": list(points_np.shape),
        "occupancy_voxelized": list(occ.shape),
        "vfe_features": list(vfe_features.shape),
        "vfe_coords": list(vfe_coords.shape),
        "bev_dense": list(bev_dense.shape),
        "sem_bev_0": list(sem_bev[0].shape),
        "sem_bev_1": list(sem_bev[1].shape),
        "sem_bev_2": list(sem_bev[2].shape),
        "pred_argmax": list(pred_argmax.shape),
        "target_labels": list(target_labels.shape),
        "occupancy_input": list(occupancy_input.shape),
        "bev_dense_input": list(bev_dense.shape),
        "sem_bev_0_input": list(sem_bev[0].shape),
        "sem_bev_1_input": list(sem_bev[1].shape),
        "sem_bev_2_input": list(sem_bev[2].shape),
        "full_coord": list(full_coord.shape),
        "scale_bxyz_2": list(scale_bxyz[2].shape),
        "scale_bxyz_4": list(scale_bxyz[4].shape),
        "scale_bxyz_8": list(scale_bxyz[8].shape),
    }
    dtypes = {
        "points": "float32",
        "occupancy_voxelized": "uint8",
        "vfe_features": "float32",
        "vfe_coords": "int32",
        "bev_dense": "float32",
        "sem_bev_0": "float32",
        "sem_bev_1": "float32",
        "sem_bev_2": "float32",
        "pred_argmax": "uint8",
        "target_labels": "uint8",
        "occupancy_input": "float32",
        "bev_dense_input": "float32",
        "sem_bev_0_input": "float32",
        "sem_bev_1_input": "float32",
        "sem_bev_2_input": "float32",
        "full_coord": "int32",
        "scale_bxyz_2": "int32",
        "scale_bxyz_4": "int32",
        "scale_bxyz_8": "int32",
    }
    dense_input_shapes = {
        "occupancy_input": list(occupancy_input.shape),
        "bev_dense_input": list(bev_dense.shape),
        "sem_bev_0_input": list(sem_bev[0].shape),
        "sem_bev_1_input": list(sem_bev[1].shape),
        "sem_bev_2_input": list(sem_bev[2].shape),
    }
    meta = {
        "frame": frame,
        "num_points": num_points,
        "num_voxels": int(vfe_coords.shape[0]),
        "reference_miou": reference_miou,
        "shapes": shapes,
        "dtypes": dtypes,
        "dense_inputs": dense_input_shapes,
    }
    # Also expose tensor shapes at top level for convenience of downstream tests.
    for key, shape in shapes.items():
        meta[key] = shape
    save_json(frame_dir / "meta.json", meta)

    print(
        f"  frame_{frame}: points={num_points} voxels={vfe_coords.shape[0]} "
        f"reference_miou={reference_miou:.6f}"
    )
    del example, scores, logits, target, target_np, occupancy_example
    torch.cuda.empty_cache()


def export_sparse_ops():
    print("Exporting op_sparse_ops ...")
    set_seed(0)
    directory = FIXTURES_DIR / "op_sparse_ops"
    directory.mkdir(parents=True, exist_ok=True)

    K, U, C = 64, 24, 8
    rng = np.random.RandomState(0)
    grid = np.array(
        [(x, y, z) for x in range(8) for y in range(8) for z in range(8)],
        dtype=np.int32,
    )
    chosen = rng.choice(len(grid), size=U, replace=False)
    unique_coords = np.unique(grid[chosen], axis=0).astype(np.int32)
    if unique_coords.shape != (U, 3):
        raise RuntimeError(f"unexpected unique coords shape {unique_coords.shape}")

    # First U rows are the sorted unique coords; append shuffled duplicate rows
    # so the fixture contains both duplicates and out-of-order entries.
    suffix = unique_coords[rng.randint(0, U, size=K - U)].copy()
    rng.shuffle(suffix)
    coords = np.concatenate([unique_coords, suffix], axis=0).astype(np.int32)
    if not any(
        tuple(coords[i]) > tuple(coords[i + 1]) for i in range(K - 1)
    ):
        # Force an inversion in the duplicate suffix if the shuffle happened to
        # keep the whole array sorted.
        suffix = suffix[::-1].copy()
        coords = np.concatenate([unique_coords, suffix], axis=0).astype(np.int32)
    if not any(
        tuple(coords[i]) > tuple(coords[i + 1]) for i in range(K - 1)
    ):
        raise RuntimeError("failed to build disordered coords fixture")

    uq, inverse = np.unique(coords, axis=0, return_inverse=True)
    if not np.array_equal(uq, unique_coords):
        raise RuntimeError("unique coords mismatch after construction")
    if not np.array_equal(inverse[:U], np.arange(U)):
        raise RuntimeError("expected first U rows to map to their own unique row")
    idx = inverse.astype(np.int32)

    set_seed(0)
    src = rng.standard_normal((K, C)).astype(np.float32)
    # Keep representative rows maximal per scatter bin. This makes both
    # gather semantics (gather from src or from scatter max) identical.
    for r in range(U, K):
        b = int(idx[r])
        if b >= U:
            raise RuntimeError("invalid scatter index")
        noise = (np.abs(rng.standard_normal(C)) * 0.5 + 0.1).astype(np.float32)
        src[r] = src[b] - noise
    src = np.ascontiguousarray(src, dtype=np.float32)

    import torch_scatter

    src_t = torch.from_numpy(src)
    idx_t = torch.from_numpy(idx.astype(np.int64))
    max_t = torch_scatter.scatter_max(src_t, idx_t, dim=0, dim_size=U)[0]
    mean_t = torch_scatter.scatter_mean(src_t, idx_t, dim=0, dim_size=U)
    max_arr = np.ascontiguousarray(max_t.detach().cpu().numpy(), dtype=np.float32)
    mean_arr = np.ascontiguousarray(mean_t.detach().cpu().numpy(), dtype=np.float32)
    gather_arr = np.ascontiguousarray(src[idx], dtype=np.float32)
    if max_arr.shape != (U, C) or mean_arr.shape != (U, C) or gather_arr.shape != (K, C):
        raise RuntimeError("unexpected scatter op output shape")
    if not np.all(np.isfinite(max_arr)) or not np.all(np.isfinite(mean_arr)):
        raise RuntimeError("non-finite sparse op output")
    if not np.array_equal(max_arr[idx], gather_arr):
        raise RuntimeError("expected gather to match max[idx] construction")

    save_bin(directory / "coords.bin", coords, "int32")
    save_bin(directory / "unique_coords.bin", unique_coords, "int32")
    save_bin(directory / "unique_inverse.bin", inverse.astype(np.int32), "int32")
    save_bin(directory / "src.bin", src, "float32")
    save_bin(directory / "idx.bin", idx, "int32")
    save_bin(directory / "max.bin", max_arr, "float32")
    save_bin(directory / "mean.bin", mean_arr, "float32")
    save_bin(directory / "gather.bin", gather_arr, "float32")

    shapes = {
        "coords": [K, 3],
        "unique_coords": [U, 3],
        "unique_inverse": [K],
        "src": [K, C],
        "idx": [K],
        "max": [U, C],
        "mean": [U, C],
        "gather": [K, C],
    }
    dtypes = {
        "coords": "int32",
        "unique_coords": "int32",
        "unique_inverse": "int32",
        "src": "float32",
        "idx": "int32",
        "max": "float32",
        "mean": "float32",
        "gather": "float32",
    }
    meta = {
        "K": K,
        "U": U,
        "C": C,
        "channels": C,
        "num_src": K,
        "num_unique": U,
        "shapes": shapes,
        "dtypes": dtypes,
        "operations": {
            "unique_coords": "lexicographically sorted unique rows of coords",
            "unique_inverse": "coords[i] == unique_coords[unique_inverse[i]]",
            "idx": "scatter destination row per src row (values in [0,U))",
            "max": "scatter_max(src, idx, dim=0, dim_size=U)",
            "mean": "scatter_mean(src, idx, dim=0, dim_size=U)",
            "gather": "src[idx] row gather",
        },
    }
    for key, shape in shapes.items():
        meta[key] = shape
    save_json(directory / "meta.json", meta)
    print(f"  op_sparse_ops: K={K} U={U} C={C}")


def export_sparseconv(kernel_size):
    import spconv.pytorch as spconv

    prefix = f"op_sparseconv_k{kernel_size}"
    print(f"Exporting {prefix} ...")
    directory = FIXTURES_DIR / prefix
    directory.mkdir(parents=True, exist_ok=True)

    # Real SSC-RS 1x1 submanifold layers have Cin == Cout (square). Keep the
    # k=1 fixture square as well; its output is computed with the standard
    # cross-correlation formula below, not spconv2's conv1x1 fast path.
    if kernel_size == 1:
        M, Cin, Cout = 64, 8, 8
    else:
        M, Cin, Cout = 64, 8, 16
    grid_size = 5
    rng = np.random.RandomState(0)
    chosen = rng.choice(grid_size ** 3, size=M, replace=False)
    x = chosen // (grid_size * grid_size)
    y = (chosen // grid_size) % grid_size
    z = chosen % grid_size
    coords_xyz = np.stack([x, y, z], axis=1).astype(np.int32)
    coords_xyz = np.unique(coords_xyz, axis=0).astype(np.int32)
    if coords_xyz.shape != (M, 3):
        raise RuntimeError(f"unexpected coords shape {coords_xyz.shape}")

    set_seed(0)
    features_t = torch.randn(M, Cin, dtype=torch.float32)
    weight_t = torch.randn(
        Cout, kernel_size, kernel_size, kernel_size, Cin, dtype=torch.float32
    ) * 0.25

    features_np = features_t.numpy().astype(np.float32, copy=False)
    weight_np = np.ascontiguousarray(weight_t.numpy(), dtype=np.float32)
    if kernel_size == 1:
        # Standard 1x1x1 cross-correlation with canonical KRSC weight
        # [Cout,1,1,1,Cin]: out_features = features @ weight_2d.T.
        # Compute directly instead of calling spconv2's conv1x1 fast path,
        # which computes features @ weight.reshape(Cin, Cout).
        with torch.no_grad():
            out_features_t = torch.mm(
                features_t, weight_t.reshape(Cout, Cin).T
            )
        out_features = np.ascontiguousarray(
            out_features_t.numpy(), dtype=np.float32
        )
        out_coords = np.ascontiguousarray(coords_xyz, dtype=np.int32).copy()
        manual = (
            features_np.astype(np.float64)
            @ weight_np.reshape(Cout, Cin).astype(np.float64).T
        )
        max_diff = float(np.max(np.abs(manual - out_features.astype(np.float64))))
        if max_diff > 1e-3:
            raise RuntimeError(
                f"standard k=1 conv verification failed, max diff {max_diff}"
            )
    else:
        module = spconv.SubMConv3d(
            Cin,
            Cout,
            kernel_size,
            bias=False,
            indice_key=f"fixture_k{kernel_size}",
        ).cuda()
        module.eval()
        if module.bias is not None:
            raise RuntimeError("SubMConv3d unexpectedly has bias")
        if tuple(module.weight.shape) != tuple(weight_t.shape):
            raise RuntimeError(
                f"spconv weight shape {tuple(module.weight.shape)} != {tuple(weight_t.shape)}"
            )
        with torch.no_grad():
            module.weight.copy_(weight_t.cuda())

        # spconv spatial order used by upstream SSC-RS is [z, y, x]; fixture coords
        # are stored as [x, y, z]. Kernel axes therefore map kD<-z, kH<-y, kW<-x.
        indices = torch.zeros((M, 4), dtype=torch.int32, device="cuda")
        indices[:, 0] = 0
        indices[:, 1] = torch.from_numpy(coords_xyz[:, 2]).to("cuda")  # z
        indices[:, 2] = torch.from_numpy(coords_xyz[:, 1]).to("cuda")  # y
        indices[:, 3] = torch.from_numpy(coords_xyz[:, 0]).to("cuda")  # x
        spatial_shape = [grid_size, grid_size, grid_size]  # [z, y, x]
        sparse_in = spconv.SparseConvTensor(
            features_t.cuda().contiguous(), indices, spatial_shape, 1
        )
        with torch.no_grad():
            sparse_out = module(sparse_in)

        out_indices = sparse_out.indices.detach().cpu().numpy().astype(np.int32)
        out_features_raw = sparse_out.features.detach().cpu().numpy().astype(np.float32)
        if out_indices.shape != (M, 4) or out_features_raw.shape != (M, Cout):
            raise RuntimeError(
                f"unexpected spconv output shapes {out_indices.shape}, {out_features_raw.shape}"
            )
        if not np.all(out_indices[:, 0] == 0):
            raise RuntimeError("unexpected batch index in spconv output")
        out_coords_raw = np.stack(
            [out_indices[:, 3], out_indices[:, 2], out_indices[:, 1]], axis=1
        ).astype(np.int32)

        out_pos = {tuple(row): i for i, row in enumerate(out_coords_raw.tolist())}
        expected_pos = {tuple(row): i for i, row in enumerate(coords_xyz.tolist())}
        if len(out_pos) != M or set(out_pos) != set(expected_pos):
            raise RuntimeError("spconv output coords do not match input coords")
        order = [out_pos[tuple(row)] for row in coords_xyz.tolist()]
        out_features = np.ascontiguousarray(out_features_raw[order], dtype=np.float32)
        out_coords = np.ascontiguousarray(out_coords_raw[order], dtype=np.int32)
        if not np.array_equal(out_coords, coords_xyz):
            raise RuntimeError("aligned out_coords differ from input coords")
        lookup = {tuple(int(v) for v in row): i for i, row in enumerate(coords_xyz)}
        center = kernel_size // 2
        manual = np.zeros((M, Cout), dtype=np.float64)
        for i, row in enumerate(coords_xyz):
            cx, cy, cz = (int(v) for v in row)
            for kd in range(kernel_size):
                dz = kd - center
                for kh in range(kernel_size):
                    dy = kh - center
                    for kw in range(kernel_size):
                        dx = kw - center
                        j = lookup.get((cx + dx, cy + dy, cz + dz))
                        if j is not None:
                            manual[i] += (
                                features_np[j].astype(np.float64)
                                @ weight_np[:, kd, kh, kw, :].astype(np.float64).T
                            )
        max_diff = float(np.max(np.abs(manual - out_features.astype(np.float64))))
        if max_diff > 1e-3:
            raise RuntimeError(f"spconv fixture manual verification failed, max diff {max_diff}")

    save_bin(directory / "features.bin", features_np, "float32")
    save_bin(directory / "coords.bin", coords_xyz, "int32")
    save_bin(directory / "weight.bin", weight_np, "float32")
    save_bin(directory / "out_features.bin", out_features, "float32")
    save_bin(directory / "out_coords.bin", out_coords, "int32")

    shapes = {
        "features": [M, Cin],
        "coords": [M, 3],
        "weight": [Cout, kernel_size, kernel_size, kernel_size, Cin],
        "out_features": [M, Cout],
        "out_coords": [M, 3],
    }
    dtypes = {
        "features": "float32",
        "coords": "int32",
        "weight": "float32",
        "out_features": "float32",
        "out_coords": "int32",
    }
    meta = {
        "kernel_size": kernel_size,
        "in_channels": Cin,
        "out_channels": Cout,
        "bias": False,
        "num_voxels": M,
        "shapes": shapes,
        "dtypes": dtypes,
        "weight_layout": "[Cout,kD,kH,kW,Cin]",
        "coord_order": "x,y,z",
        "spconv_spatial_order": "z,y,x",
        "axis_mapping": {"kD": "z", "kH": "y", "kW": "x"},
    }
    if kernel_size == 1:
        meta["conv1x1_formula"] = "features @ weight.reshape(Cout, Cin).T"
    for key, shape in shapes.items():
        meta[key] = shape
    save_json(directory / "meta.json", meta)
    print(f"  {prefix}: M={M} Cin={Cin} Cout={Cout} manual_max_diff={max_diff:.3e}")


def main():
    if not WEIGHTS_PATH.is_file():
        raise RuntimeError(f"missing weights: {WEIGHTS_PATH}")
    if not CONFIG_FILE.is_file():
        raise RuntimeError(f"missing upstream config: {CONFIG_FILE}")
    if not DATA_ROOT.is_dir():
        raise RuntimeError(f"missing dataset sequences root: {DATA_ROOT}")

    # Match upstream test/validate determinism settings where applicable and
    # make scattered reductions deterministic for reproducible golden fixtures.
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    set_seed(0)

    fixtures_dir = FIXTURES_DIR
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    model, cfg = load_reference_model()
    model.to("cuda")
    model.eval()

    dataset = SemanticKitti(
        str(DATA_ROOT),
        str(CONFIG_FILE),
        "valid",
        cfg["DATASET"]["LIMS"],
        cfg["DATASET"]["SIZES"],
        augmentation=False,
        shuffle_index=False,
    )
    if len(dataset) < len(FRAMES):
        raise RuntimeError(f"dataset has {len(dataset)} frames, expected at least {len(FRAMES)}")
    for i, frame in enumerate(FRAMES):
        export_frame(model, cfg, dataset, i, frame)

    export_sparse_ops()
    export_sparseconv(1)
    export_sparseconv(3)
    print(f"All fixtures exported under {fixtures_dir}")


if __name__ == "__main__":
    main()
