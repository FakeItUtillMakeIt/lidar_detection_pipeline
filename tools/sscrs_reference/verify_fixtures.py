#!/usr/bin/env python3
"""Verify SSC-RS golden fixtures produced by export_fixtures.py.

Returns 0 if every required fixture file is present with the expected dtype,
byte size, shape, value range and ordering, otherwise prints each failing item
and returns 1.

This script intentionally depends only on the Python standard library so it can
be run with the system python3 as well as the reference venv.
"""

import array
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = REPO_ROOT / "assets" / "sscrs_assets"
FIXTURES_DIR = ASSET_DIR / "fixtures"

FRAMES = ("000000", "000001", "000002")

DTYPE_ITEMSIZE = {"float32": 4, "int32": 4, "uint8": 1}
DTYPE_ARRAY_CODE = {"float32": "f", "int32": "i", "uint8": "B"}

# (meta key, relative path under frame dir, dtype, fixed expected shape or None)
FRAME_FILES = (
    ("points", "points.bin", "float32", None),
    ("occupancy_voxelized", "occupancy_voxelized.bin", "uint8", [256, 256, 32]),
    ("vfe_features", "vfe_features.bin", "float32", None),
    ("vfe_coords", "vfe_coords.bin", "int32", None),
    ("full_coord", "full_coord.bin", "int32", None),
    ("scale_bxyz_2", "scale_bxyz_2.bin", "int32", None),
    ("scale_bxyz_4", "scale_bxyz_4.bin", "int32", None),
    ("scale_bxyz_8", "scale_bxyz_8.bin", "int32", None),
    ("bev_dense", "bev_dense.bin", "float32", [1, 32, 256, 256]),
    ("sem_bev_0", "sem_bev_0.bin", "float32", [1, 64, 128, 128]),
    ("sem_bev_1", "sem_bev_1.bin", "float32", [1, 128, 64, 64]),
    ("sem_bev_2", "sem_bev_2.bin", "float32", [1, 256, 32, 32]),
    ("pred_argmax", "pred_argmax.bin", "uint8", [256, 256, 32]),
    ("target_labels", "target_labels.bin", "uint8", [256, 256, 32]),
    ("occupancy_input", "dense_inputs/occupancy_input.bin", "float32", [1, 1, 32, 256, 256]),
    ("bev_dense_input", "dense_inputs/bev_dense_input.bin", "float32", [1, 32, 256, 256]),
    ("sem_bev_0_input", "dense_inputs/sem_bev_0_input.bin", "float32", [1, 64, 128, 128]),
    ("sem_bev_1_input", "dense_inputs/sem_bev_1_input.bin", "float32", [1, 128, 64, 64]),
    ("sem_bev_2_input", "dense_inputs/sem_bev_2_input.bin", "float32", [1, 256, 32, 32]),
)

DENSE_INPUT_KEYS = (
    "occupancy_input",
    "bev_dense_input",
    "sem_bev_0_input",
    "sem_bev_1_input",
    "sem_bev_2_input",
)

OP_SPARSE_OPS_FILES = (
    ("coords", "coords.bin", "int32"),
    ("unique_coords", "unique_coords.bin", "int32"),
    ("unique_inverse", "unique_inverse.bin", "int32"),
    ("src", "src.bin", "float32"),
    ("idx", "idx.bin", "int32"),
    ("max", "max.bin", "float32"),
    ("mean", "mean.bin", "float32"),
    ("gather", "gather.bin", "float32"),
)

SPARSECONV_FILES = (
    ("features", "features.bin", "float32"),
    ("coords", "coords.bin", "int32"),
    ("weight", "weight.bin", "float32"),
    ("out_features", "out_features.bin", "float32"),
    ("out_coords", "out_coords.bin", "int32"),
)

LIBS = ((0.0, 51.2), (-25.6, 25.6), (-2.0, 4.4))


class Checker:
    def __init__(self):
        self.failures = []

    def check(self, name, ok, detail=""):
        if ok:
            print(f"PASS: {name}")
        else:
            msg = name if not detail else f"{name}: {detail}"
            self.failures.append(msg)
            print(f"FAIL: {msg}")
        return bool(ok)

    def fail(self, name, detail=""):
        return self.check(name, False, detail)


def is_int_list(value):
    return isinstance(value, list) and all(
        isinstance(v, int) and not isinstance(v, bool) for v in value
    )


def numel(shape):
    n = 1
    for dim in shape:
        n *= dim
    return n


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_typed(path, dtype):
    code = DTYPE_ARRAY_CODE[dtype]
    itemsize = DTYPE_ITEMSIZE[dtype]
    data = path.read_bytes()
    arr = array.array(code)
    if arr.itemsize != itemsize:
        raise RuntimeError(
            f"array code {code!r} itemsize {arr.itemsize} != expected {itemsize}"
        )
    arr.frombytes(data)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def all_finite(values):
    return all(math.isfinite(float(v)) for v in values)


def load_meta_shapes(meta):
    shapes = meta.get("shapes")
    if not isinstance(shapes, dict):
        return None
    for key, _rel, _dtype, _fixed in FRAME_FILES:
        if key not in shapes or not is_int_list(shapes[key]):
            return None
    return shapes


def check_common_files(checker, directory, meta, specs, prefix):
    """Check existence, expected dtype metadata, shape and byte size."""
    files_ok = True
    meta_ok = True
    shapes = meta.get("shapes") if isinstance(meta, dict) else None
    dtypes = meta.get("dtypes") if isinstance(meta, dict) else None
    if not isinstance(shapes, dict):
        checker.fail(f"{prefix} meta.json has 'shapes' object")
        shapes = {}
        meta_ok = False
    if not isinstance(dtypes, dict):
        checker.fail(f"{prefix} meta.json has 'dtypes' object")
        dtypes = {}
        meta_ok = False

    for key, rel, dtype, fixed in specs:
        path = directory / rel
        if not path.is_file():
            checker.fail(f"{prefix} {rel} exists")
            files_ok = False
            continue
        checker.check(f"{prefix} {rel} exists", True)
        if dtypes.get(key) != dtype:
            checker.fail(
                f"{prefix} {rel} meta dtype",
                f"got {dtypes.get(key)!r}, expected {dtype!r}",
            )
        shape = shapes.get(key)
        if not is_int_list(shape) or any(d < 0 for d in shape):
            checker.fail(f"{prefix} {rel} meta shape", f"got {shape!r}")
            meta_ok = False
            continue
        expected_size = numel(shape) * DTYPE_ITEMSIZE[dtype]
        size = path.stat().st_size
        checker.check(
            f"{prefix} {rel} byte size",
            size == expected_size,
            f"got {size}, expected {expected_size} for shape {shape}",
        )
    return files_ok and meta_ok


def check_frame(checker, frame):
    prefix = f"frame_{frame}"
    directory = FIXTURES_DIR / prefix
    meta_path = directory / "meta.json"
    checker.check(f"{prefix} directory exists", directory.is_dir())
    if not directory.is_dir():
        for _key, rel, _dtype, _fixed in FRAME_FILES:
            checker.fail(f"{prefix} {rel} exists", "frame directory missing")
        checker.fail(f"{prefix} meta.json exists", "frame directory missing")
        return

    if not meta_path.is_file():
        checker.fail(f"{prefix} meta.json exists")
        for _key, rel, _dtype, _fixed in FRAME_FILES:
            checker.fail(f"{prefix} {rel} exists", "meta missing")
        return
    checker.check(f"{prefix} meta.json exists", True)
    try:
        meta = read_json(meta_path)
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} meta.json parses", f"{type(exc).__name__}: {exc}")
        return
    checker.check(f"{prefix} meta.json parses", isinstance(meta, dict))
    if not isinstance(meta, dict):
        return

    num_points = meta.get("num_points")
    num_voxels = meta.get("num_voxels")
    miou = meta.get("reference_miou")
    checker.check(
        f"{prefix} meta num_points",
        isinstance(num_points, int) and not isinstance(num_points, bool) and num_points > 0,
        f"got {num_points!r}",
    )
    checker.check(
        f"{prefix} meta num_voxels",
        isinstance(num_voxels, int) and not isinstance(num_voxels, bool) and num_voxels > 0,
        f"got {num_voxels!r}",
    )
    checker.check(
        f"{prefix} meta reference_miou finite",
        isinstance(miou, (int, float))
        and not isinstance(miou, bool)
        and math.isfinite(float(miou))
        and 0.0 <= float(miou) <= 1.0 + 1e-12,
        f"got {miou!r}",
    )

    files_ok = check_common_files(checker, directory, meta, FRAME_FILES, prefix)
    if not files_ok:
        return

    shapes = meta["shapes"]
    # Check fixed / cross-referenced shapes.
    points_shape = shapes["points"]
    checker.check(
        f"{prefix} points shape [N,4]",
        len(points_shape) == 2 and points_shape[1] == 4 and points_shape[0] == num_points,
        f"got {points_shape}",
    )
    for key, _rel, _dtype, fixed in FRAME_FILES:
        if fixed is not None:
            checker.check(
                f"{prefix} {key} shape",
                shapes[key] == fixed,
                f"got {shapes[key]}, expected {fixed}",
            )
    vfe_f_shape = shapes["vfe_features"]
    vfe_c_shape = shapes["vfe_coords"]
    checker.check(
        f"{prefix} vfe_features shape [M,32]",
        len(vfe_f_shape) == 2
        and vfe_f_shape[0] == num_voxels
        and vfe_f_shape[1] == 32,
        f"got {vfe_f_shape}",
    )
    checker.check(
        f"{prefix} vfe_coords shape [M,3]",
        len(vfe_c_shape) == 2
        and vfe_c_shape[0] == num_voxels
        and vfe_c_shape[1] == 3,
        f"got {vfe_c_shape}",
    )
    full_shape = shapes["full_coord"]
    checker.check(
        f"{prefix} full_coord shape [N]",
        full_shape == [num_points],
        f"got {full_shape}, expected {[num_points]}",
    )
    for scale in (2, 4, 8):
        key = f"scale_bxyz_{scale}"
        checker.check(
            f"{prefix} {key} shape [N,4]",
            shapes[key] == [num_points, 4],
            f"got {shapes[key]}, expected {[num_points, 4]}",
        )

    dense = meta.get("dense_inputs")
    if dense is not None:
        checker.check(f"{prefix} dense_inputs meta object", isinstance(dense, dict))
        if isinstance(dense, dict):
            for key in DENSE_INPUT_KEYS:
                checker.check(
                    f"{prefix} dense_inputs.{key} shape",
                    dense.get(key) == shapes[key],
                    f"got {dense.get(key)!r}, expected {shapes[key]!r}",
                )

    # Byte content checks.
    try:
        points = read_typed(directory / "points.bin", "float32")
        n_points = len(points) // 4
        checker.check(
            f"{prefix} points length matches shape",
            len(points) == numel(points_shape) and n_points == num_points,
        )
        ok = True
        for i in range(n_points):
            base = i * 4
            x, y, z = points[base], points[base + 1], points[base + 2]
            vals = (x, y, z)
            if not all(math.isfinite(float(v)) for v in vals):
                ok = False
                break
            for value, (lo, hi) in zip(vals, LIBS):
                if not (value > lo + 0.0001 and value < hi - 0.0001):
                    ok = False
                    break
            if not ok:
                break
        checker.check(
            f"{prefix} points finite and strictly inside LIMS",
            ok,
            "found non-finite or boundary/out-of-range point",
        )
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} points content", f"{type(exc).__name__}: {exc}")

    occ_bytes = None
    vfe_coords = None
    try:
        occ_bytes = (directory / "occupancy_voxelized.bin").read_bytes()
        checker.check(
            f"{prefix} occupancy_voxelized values in {{0,1}}",
            all(v in (0, 1) for v in occ_bytes),
        )
        nonzero = sum(1 for v in occ_bytes if v != 0)
        checker.check(
            f"{prefix} occupancy_voxelized count == num_voxels",
            nonzero == num_voxels,
            f"got {nonzero}, num_voxels={num_voxels}",
        )
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} occupancy_voxelized content", f"{type(exc).__name__}: {exc}")

    try:
        vfe_coords_arr = read_typed(directory / "vfe_coords.bin", "int32")
        n_rows = len(vfe_coords_arr) // 3
        checker.check(
            f"{prefix} vfe_coords length matches shape",
            len(vfe_coords_arr) == numel(vfe_c_shape) and n_rows == num_voxels,
        )
        coords = [
            (int(vfe_coords_arr[i * 3]), int(vfe_coords_arr[i * 3 + 1]), int(vfe_coords_arr[i * 3 + 2]))
            for i in range(n_rows)
        ]
        vfe_coords = coords
        sorted_unique = all(
            coords[i] < coords[i + 1] for i in range(len(coords) - 1)
        )
        checker.check(f"{prefix} vfe_coords lexicographically sorted unique", sorted_unique)
        in_range = all(
            0 <= x < 256 and 0 <= y < 256 and 0 <= z < 32 for x, y, z in coords
        )
        checker.check(f"{prefix} vfe_coords in grid range", in_range)
        if occ_bytes is not None:
            occ_coords = [
                (idx // (256 * 32), (idx // 32) % 256, idx % 32)
                for idx, v in enumerate(occ_bytes)
                if v != 0
            ]
            checker.check(
                f"{prefix} vfe_coords equals nonzero occupancy voxels",
                coords == occ_coords,
                f"vfe={len(coords)}, occupancy={len(occ_coords)}",
            )
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} vfe_coords content", f"{type(exc).__name__}: {exc}")

    try:
        full_arr = read_typed(directory / "full_coord.bin", "int32")
        full = [int(v) for v in full_arr]
        checker.check(
            f"{prefix} full_coord length matches shape",
            len(full) == numel(shapes["full_coord"]),
        )
        checker.check(
            f"{prefix} full_coord N_filtered == num_points",
            len(full) == num_points,
            f"got {len(full)}, num_points={num_points}",
        )
        checker.check(
            f"{prefix} full_coord values in [0,num_voxels)",
            all(0 <= v < num_voxels for v in full),
        )
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} full_coord content", f"{type(exc).__name__}: {exc}")

    for scale in (2, 4, 8):
        key = f"scale_bxyz_{scale}"
        try:
            arr = read_typed(directory / f"{key}.bin", "int32")
            checker.check(
                f"{prefix} {key} length matches shape",
                len(arr) == numel(shapes[key]),
            )
            n_rows = len(arr) // 4
            checker.check(
                f"{prefix} {key} N_filtered == num_points",
                n_rows == num_points,
                f"got {n_rows}, num_points={num_points}",
            )
            checker.check(
                f"{prefix} {key} batch column all zero",
                all(arr[i * 4] == 0 for i in range(n_rows)),
            )
            x_limit, y_limit, z_limit = 256 // scale, 256 // scale, 32 // scale
            in_range = all(
                0 <= arr[i * 4 + 1] < x_limit
                and 0 <= arr[i * 4 + 2] < y_limit
                and 0 <= arr[i * 4 + 3] < z_limit
                for i in range(n_rows)
            )
            checker.check(
                f"{prefix} {key} indices in grid bounds",
                in_range,
                f"expected x<{x_limit}, y<{y_limit}, z<{z_limit}",
            )
        except Exception as exc:  # noqa: BLE001
            checker.fail(f"{prefix} {key} content", f"{type(exc).__name__}: {exc}")

    try:
        vfe_features = read_typed(directory / "vfe_features.bin", "float32")
        checker.check(
            f"{prefix} vfe_features length matches shape",
            len(vfe_features) == numel(vfe_f_shape),
        )
        checker.check(f"{prefix} vfe_features finite", all_finite(vfe_features))
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} vfe_features content", f"{type(exc).__name__}: {exc}")

    for key in ("bev_dense", "sem_bev_0", "sem_bev_1", "sem_bev_2"):
        try:
            arr = read_typed(directory / f"{key}.bin", "float32")
            checker.check(
                f"{prefix} {key} length matches shape",
                len(arr) == numel(shapes[key]),
            )
            checker.check(f"{prefix} {key} finite", all_finite(arr))
        except Exception as exc:  # noqa: BLE001
            checker.fail(f"{prefix} {key} content", f"{type(exc).__name__}: {exc}")

    try:
        pred = (directory / "pred_argmax.bin").read_bytes()
        checker.check(f"{prefix} pred_argmax values in 0..19", all(v <= 19 for v in pred))
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} pred_argmax content", f"{type(exc).__name__}: {exc}")

    try:
        target = (directory / "target_labels.bin").read_bytes()
        checker.check(
            f"{prefix} target_labels values in 0..19 or 255",
            all(v <= 19 or v == 255 for v in target),
        )
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} target_labels content", f"{type(exc).__name__}: {exc}")

    # Dense inputs must exactly mirror the captured upstream tensors where the
    # layout is unchanged, and occupancy_input must be the permuted 0/1 grid.
    try:
        for src_key, input_key in (
            ("bev_dense", "bev_dense_input"),
            ("sem_bev_0", "sem_bev_0_input"),
            ("sem_bev_1", "sem_bev_1_input"),
            ("sem_bev_2", "sem_bev_2_input"),
        ):
            src_bytes = (directory / f"{src_key}.bin").read_bytes()
            dst_bytes = (directory / "dense_inputs" / f"{input_key}.bin").read_bytes()
            checker.check(
                f"{prefix} {input_key} matches {src_key}",
                src_bytes == dst_bytes,
            )

        occ_input = read_typed(directory / "dense_inputs" / "occupancy_input.bin", "float32")
        checker.check(
            f"{prefix} occupancy_input length matches shape",
            len(occ_input) == numel(shapes["occupancy_input"]),
        )
        checker.check(
            f"{prefix} occupancy_input values in {{0,1}}",
            all(v == 0.0 or v == 1.0 for v in occ_input),
        )
        checker.check(
            f"{prefix} occupancy_input finite",
            all_finite(occ_input),
        )
        count_input = sum(1 for v in occ_input if v != 0.0)
        checker.check(
            f"{prefix} occupancy_input count == num_voxels",
            count_input == num_voxels,
            f"got {count_input}, num_voxels={num_voxels}",
        )
        if vfe_coords is not None:
            layout_ok = True
            for x, y, z in vfe_coords:
                # [1,1,32,256,256] contiguous C order index: z*256*256 + y*256 + x
                if occ_input[(z * 256 + y) * 256 + x] != 1.0:
                    layout_ok = False
                    break
            checker.check(
                f"{prefix} occupancy_input z,y,x layout matches occupancy_voxelized",
                layout_ok,
            )
        for key in ("bev_dense_input", "sem_bev_0_input", "sem_bev_1_input", "sem_bev_2_input"):
            arr = read_typed(directory / "dense_inputs" / f"{key}.bin", "float32")
            checker.check(
                f"{prefix} {key} length matches shape",
                len(arr) == numel(shapes[key]),
            )
            checker.check(f"{prefix} {key} finite", all_finite(arr))
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} dense_inputs content", f"{type(exc).__name__}: {exc}")


def check_op_sparse_ops(checker):
    prefix = "op_sparse_ops"
    directory = FIXTURES_DIR / prefix
    checker.check(f"{prefix} directory exists", directory.is_dir())
    if not directory.is_dir():
        for _key, rel, _dtype in OP_SPARSE_OPS_FILES:
            checker.fail(f"{prefix} {rel} exists", "directory missing")
        checker.fail(f"{prefix} meta.json exists", "directory missing")
        return

    meta_path = directory / "meta.json"
    meta = None
    if checker.check(f"{prefix} meta.json exists", meta_path.is_file()):
        try:
            meta = read_json(meta_path)
            checker.check(f"{prefix} meta.json parses", isinstance(meta, dict))
        except Exception as exc:  # noqa: BLE001
            checker.fail(f"{prefix} meta.json parses", f"{type(exc).__name__}: {exc}")
    if not isinstance(meta, dict):
        for _key, rel, _dtype in OP_SPARSE_OPS_FILES:
            checker.fail(f"{prefix} {rel} exists", "meta missing")
        return

    specs = [(key, rel, dtype, None) for key, rel, dtype in OP_SPARSE_OPS_FILES]
    if not check_common_files(checker, directory, meta, specs, prefix):
        return

    shapes = meta["shapes"]
    coords_shape = shapes["coords"]
    unique_shape = shapes["unique_coords"]
    src_shape = shapes["src"]
    checker.check(
        f"{prefix} coords shape [K,3]",
        len(coords_shape) == 2 and coords_shape[1] == 3 and coords_shape[0] > 0,
        f"got {coords_shape}",
    )
    checker.check(
        f"{prefix} unique_coords shape [U,3]",
        len(unique_shape) == 2 and unique_shape[1] == 3,
        f"got {unique_shape}",
    )
    checker.check(
        f"{prefix} src shape [K,C]",
        len(src_shape) == 2 and src_shape[0] == coords_shape[0] and src_shape[1] > 0,
        f"got {src_shape}",
    )
    K = coords_shape[0]
    U = unique_shape[0]
    C = src_shape[1]
    expected_shapes = {
        "unique_inverse": [K],
        "idx": [K],
        "max": [U, C],
        "mean": [U, C],
        "gather": [K, C],
    }
    for key, shape in expected_shapes.items():
        checker.check(
            f"{prefix} {key} shape",
            shapes[key] == shape,
            f"got {shapes[key]}, expected {shape}",
        )
    checker.check(f"{prefix} K > U > 0 (duplicates present)", K > U > 0, f"K={K}, U={U}")
    for key, expected in (("K", K), ("U", U), ("C", C)):
        if key in meta:
            checker.check(f"{prefix} meta {key}", meta[key] == expected, f"got {meta[key]}, expected {expected}")

    try:
        coords_arr = read_typed(directory / "coords.bin", "int32")
        coords = [
            (int(coords_arr[i * 3]), int(coords_arr[i * 3 + 1]), int(coords_arr[i * 3 + 2]))
            for i in range(K)
        ]
        checker.check(
            f"{prefix} coords has out-of-order rows",
            any(coords[i] > coords[i + 1] for i in range(K - 1)),
        )
        unique_arr = read_typed(directory / "unique_coords.bin", "int32")
        unique = [
            (int(unique_arr[i * 3]), int(unique_arr[i * 3 + 1]), int(unique_arr[i * 3 + 2]))
            for i in range(U)
        ]
        checker.check(
            f"{prefix} unique_coords lexicographically sorted unique",
            all(unique[i] < unique[i + 1] for i in range(U - 1)),
        )
        inv_arr = read_typed(directory / "unique_inverse.bin", "int32")
        inv = [int(v) for v in inv_arr]
        checker.check(
            f"{prefix} unique_inverse values in 0..U-1",
            all(0 <= v < U for v in inv),
        )
        checker.check(
            f"{prefix} unique_inverse covers all unique rows",
            set(inv) == set(range(U)),
        )
        checker.check(
            f"{prefix} unique_coords[unique_inverse] == coords",
            all(unique[inv[i]] == coords[i] for i in range(K)),
        )

        idx_arr = read_typed(directory / "idx.bin", "int32")
        idx = [int(v) for v in idx_arr]
        checker.check(f"{prefix} idx values in 0..U-1", all(0 <= v < U for v in idx))

        src = read_typed(directory / "src.bin", "float32")
        max_arr = read_typed(directory / "max.bin", "float32")
        mean_arr = read_typed(directory / "mean.bin", "float32")
        gather_arr = read_typed(directory / "gather.bin", "float32")
        checker.check(f"{prefix} src finite", all_finite(src))
        checker.check(f"{prefix} max finite", all_finite(max_arr))
        checker.check(f"{prefix} mean finite", all_finite(mean_arr))
        checker.check(f"{prefix} gather finite", all_finite(gather_arr))

        # Compute reference scatter max/mean and gather src[idx].
        max_ref = [[-math.inf] * C for _ in range(U)]
        sum_ref = [[0.0] * C for _ in range(U)]
        cnt = [0] * U
        for i, b in enumerate(idx):
            cnt[b] += 1
            base = i * C
            for j in range(C):
                v = float(src[base + j])
                if v > max_ref[b][j]:
                    max_ref[b][j] = v
                sum_ref[b][j] += v
        mean_ref = [
            [sum_ref[b][j] / cnt[b] if cnt[b] else 0.0 for j in range(C)]
            for b in range(U)
        ]
        ok_max = all(
            math.isfinite(max_ref[b][j])
            and abs(float(max_arr[b * C + j]) - max_ref[b][j]) <= 1e-4
            for b in range(U)
            for j in range(C)
        )
        ok_mean = all(
            abs(float(mean_arr[b * C + j]) - mean_ref[b][j]) <= 1e-4
            for b in range(U)
            for j in range(C)
        )
        ok_gather = all(
            abs(float(gather_arr[i * C + j]) - float(src[idx[i] * C + j])) <= 1e-6
            for i in range(K)
            for j in range(C)
        )
        checker.check(f"{prefix} max matches scatter_max(src, idx)", ok_max)
        checker.check(f"{prefix} mean matches scatter_mean(src, idx)", ok_mean)
        checker.check(f"{prefix} gather matches src[idx]", ok_gather)
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} content", f"{type(exc).__name__}: {exc}")


def check_sparseconv(checker, kernel_size):
    prefix = f"op_sparseconv_k{kernel_size}"
    directory = FIXTURES_DIR / prefix
    checker.check(f"{prefix} directory exists", directory.is_dir())
    if not directory.is_dir():
        for _key, rel, _dtype in SPARSECONV_FILES:
            checker.fail(f"{prefix} {rel} exists", "directory missing")
        checker.fail(f"{prefix} meta.json exists", "directory missing")
        return

    meta_path = directory / "meta.json"
    meta = None
    if checker.check(f"{prefix} meta.json exists", meta_path.is_file()):
        try:
            meta = read_json(meta_path)
            checker.check(f"{prefix} meta.json parses", isinstance(meta, dict))
        except Exception as exc:  # noqa: BLE001
            checker.fail(f"{prefix} meta.json parses", f"{type(exc).__name__}: {exc}")
    if not isinstance(meta, dict):
        for _key, rel, _dtype in SPARSECONV_FILES:
            checker.fail(f"{prefix} {rel} exists", "meta missing")
        return

    checker.check(
        f"{prefix} meta kernel_size",
        meta.get("kernel_size") == kernel_size,
        f"got {meta.get('kernel_size')!r}",
    )
    checker.check(
        f"{prefix} meta bias=false",
        meta.get("bias") is False,
        f"got {meta.get('bias')!r}",
    )
    cin = meta.get("in_channels")
    cout = meta.get("out_channels")
    checker.check(
        f"{prefix} meta channels",
        isinstance(cin, int) and cin > 0 and isinstance(cout, int) and cout > 0,
        f"in={cin!r}, out={cout!r}",
    )
    if kernel_size == 1:
        checker.check(
            f"{prefix} meta conv1x1 standard formula",
            meta.get("conv1x1_formula") == "features @ weight.reshape(Cout, Cin).T",
            f"got {meta.get('conv1x1_formula')!r}",
        )
        checker.check(
            f"{prefix} meta has no fast-path marker",
            "spconv_conv1x1_fast_path" not in meta,
        )

    specs = [(key, rel, dtype, None) for key, rel, dtype in SPARSECONV_FILES]
    if not check_common_files(checker, directory, meta, specs, prefix):
        return

    shapes = meta["shapes"]
    f_shape = shapes["features"]
    c_shape = shapes["coords"]
    w_shape = shapes["weight"]
    of_shape = shapes["out_features"]
    oc_shape = shapes["out_coords"]
    checker.check(
        f"{prefix} features shape [M,Cin]",
        len(f_shape) == 2 and f_shape[0] > 0 and f_shape[1] == cin,
        f"got {f_shape}",
    )
    M = f_shape[0] if len(f_shape) == 2 else 0
    checker.check(
        f"{prefix} coords shape [M,3]",
        c_shape == [M, 3],
        f"got {c_shape}, expected {[M, 3]}",
    )
    checker.check(
        f"{prefix} weight spconv2 shape [Cout,kD,kH,kW,Cin]",
        w_shape == [cout, kernel_size, kernel_size, kernel_size, cin],
        f"got {w_shape}, expected {[cout, kernel_size, kernel_size, kernel_size, cin]}",
    )
    checker.check(
        f"{prefix} out_features shape [M,Cout]",
        of_shape == [M, cout],
        f"got {of_shape}, expected {[M, cout]}",
    )
    checker.check(
        f"{prefix} out_coords shape [M,3]",
        oc_shape == [M, 3],
        f"got {oc_shape}, expected {[M, 3]}",
    )

    try:
        coords_arr = read_typed(directory / "coords.bin", "int32")
        coords = [
            (int(coords_arr[i * 3]), int(coords_arr[i * 3 + 1]), int(coords_arr[i * 3 + 2]))
            for i in range(M)
        ]
        checker.check(
            f"{prefix} coords lexicographically sorted unique",
            all(coords[i] < coords[i + 1] for i in range(M - 1)),
        )
        out_coords_arr = read_typed(directory / "out_coords.bin", "int32")
        out_coords = [
            (
                int(out_coords_arr[i * 3]),
                int(out_coords_arr[i * 3 + 1]),
                int(out_coords_arr[i * 3 + 2]),
            )
            for i in range(M)
        ]
        checker.check(f"{prefix} out_coords equals coords", out_coords == coords)
        features = read_typed(directory / "features.bin", "float32")
        weight = read_typed(directory / "weight.bin", "float32")
        out_features = read_typed(directory / "out_features.bin", "float32")
        checker.check(f"{prefix} features finite", all_finite(features))
        checker.check(f"{prefix} weight finite", all_finite(weight))
        checker.check(f"{prefix} out_features finite", all_finite(out_features))
        if kernel_size == 1:
            # Standard 1x1x1 cross-correlation with canonical KRSC weight
            # [Cout,1,1,1,Cin]: out = features @ weight.reshape(Cout, Cin).T,
            # i.e. weight element [o, c] = flat[o * cin + c].
            ok = True
            for i in range(M):
                for o in range(cout):
                    acc = 0.0
                    for c in range(cin):
                        w = float(weight[(o * cin + c)])
                        acc += w * float(features[i * cin + c])
                    ref = float(out_features[i * cout + o])
                    if abs(acc - ref) > 1e-4 * max(1.0, abs(ref)):
                        ok = False
                        break
                if not ok:
                    break
            checker.check(
                f"{prefix} out_features matches standard 1x1x1 conv (x @ W^T)", ok
            )
    except Exception as exc:  # noqa: BLE001
        checker.fail(f"{prefix} content", f"{type(exc).__name__}: {exc}")


def main():
    checker = Checker()
    for frame in FRAMES:
        check_frame(checker, frame)
    check_op_sparse_ops(checker)
    check_sparseconv(checker, 1)
    check_sparseconv(checker, 3)

    if checker.failures:
        print(f"\nSSC-RS fixtures check FAILED ({len(checker.failures)} failures):")
        for item in checker.failures:
            print(f"  - {item}")
        return 1
    print("\nSSC-RS fixtures check PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
