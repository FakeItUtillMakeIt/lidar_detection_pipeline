#!/usr/bin/env python3
"""Convert SSC-RS occupancy class grids (uint8 256x256x32) to PLY point clouds.

Each non-empty voxel becomes one colored PLY vertex at its voxel center in the
LiDAR coordinate frame:
    x = origin_x + (ix + 0.5) * voxel_size
    y = origin_y + (iy + 0.5) * voxel_size
    z = origin_z + (iz + 0.5) * voxel_size

Grid layout is x,y,z C-order: index = (ix * 256 + iy) * 32 + iz.
Class values are SSC-RS model classes 0..19 (0 = empty, skipped; 255 = invalid GT,
also skipped). Colors follow SemanticKITTI class colors (RGB).

Usage examples:
    # Convert golden fixtures (pred_argmax.bin / target_labels.bin) for all frames
    python3 tools/to_ply/sscrs_to_ply.py \
        --fixtures-root build/sscrs_assets/fixtures \
        --out-dir build/out/ply --kinds pred gt --format binary

    # Convert one raw occupancy .bin file
    python3 tools/to_ply/sscrs_to_ply.py \
        --input path/to/classes.bin --output build/out/ply/classes.ply

    # Convert a directory of raw .bin occupancy files
    python3 tools/to_ply/sscrs_to_ply.py \
        --input-dir path/to/raw_grids --out-dir build/out/ply --pattern '*.bin'

Requires Python 3 and numpy. No PyYAML/OpenCV dependency.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

# Default SemanticKITTI semantic colors for SSC-RS model classes 0..19 (RGB).
CLASS_COLORS_RGB = np.array(
    [
        (0, 0, 0),        # 0: unlabeled / empty
        (100, 150, 245),  # 1: car
        (100, 230, 245),  # 2: bicycle
        (30, 60, 150),    # 3: motorcycle
        (80, 30, 180),    # 4: truck
        (0, 0, 255),      # 5: other-vehicle
        (255, 30, 30),    # 6: person
        (255, 40, 200),   # 7: bicyclist
        (150, 30, 90),    # 8: motorcyclist
        (255, 0, 255),    # 9: road
        (255, 150, 255),  # 10: parking
        (75, 0, 75),      # 11: sidewalk
        (175, 0, 75),     # 12: other-ground
        (255, 200, 0),    # 13: building
        (255, 120, 50),   # 14: fence
        (0, 175, 0),      # 15: vegetation
        (135, 60, 0),     # 16: trunk
        (150, 240, 80),   # 17: terrain
        (255, 240, 150),  # 18: pole
        (255, 0, 0),      # 19: traffic-sign
    ],
    dtype=np.uint8,
)

DEFAULT_ORIGIN = (0.0, -25.6, -2.0)
DEFAULT_VOXEL_SIZE = 0.2
DEFAULT_GRID = (256, 256, 32)

_BINARY_VERTEX_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("label", "u1"),
    ]
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_fixtures_root() -> Path:
    return _repo_root() / "build" / "sscrs_assets" / "fixtures"


def _default_out_dir() -> Path:
    return _repo_root() / "build" / "out" / "ply"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert SSC-RS occupancy class grids to colored PLY point clouds.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage examples:", 1)[-1],
    )
    parser.add_argument(
        "--fixtures-root",
        type=Path,
        default=None,
        help="SSC-RS golden fixtures root containing frame_XXXXXX/ directories "
        f"(default: {_default_fixtures_root()})",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=None,
        help="Frame ids to convert in fixture mode (default: all frame_* dirs)",
    )
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=["pred", "gt"],
        default=["pred", "gt"],
        help="Fixture outputs to convert: pred (pred_argmax.bin), gt (target_labels.bin), "
        "or both (default)",
    )
    parser.add_argument("--input", type=Path, help="Single raw occupancy .bin file")
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Directory of raw occupancy .bin files (x,y,z uint8 grid)",
    )
    parser.add_argument(
        "--pattern",
        default="*.bin",
        help="Glob pattern for --input-dir (default: *.bin)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PLY path for --input mode (default: <input stem>.ply)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for fixture/--input-dir modes "
        f"(default: {_default_out_dir()})",
    )
    parser.add_argument(
        "--format",
        choices=["binary", "ascii"],
        default="binary",
        help="PLY vertex encoding (default: binary little-endian)",
    )
    parser.add_argument(
        "--no-ego",
        action="store_true",
        help="Do not add the cyan ego vehicle marker vertices (label=255)",
    )
    parser.add_argument(
        "--grid",
        type=int,
        nargs=3,
        metavar=("NX", "NY", "NZ"),
        default=list(DEFAULT_GRID),
        help="Raw grid shape in x,y,z order (default: 256 256 32)",
    )
    parser.add_argument(
        "--origin",
        type=float,
        nargs=3,
        metavar=("OX", "OY", "OZ"),
        default=list(DEFAULT_ORIGIN),
        help="Grid origin in metres (default: 0 -25.6 -2)",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=DEFAULT_VOXEL_SIZE,
        help="Voxel edge length in metres (default: 0.2)",
    )
    return parser.parse_args(argv)


def _load_grid(path: Path, grid: tuple[int, int, int]) -> np.ndarray:
    expected = grid[0] * grid[1] * grid[2]
    if not path.is_file():
        raise FileNotFoundError(f"occupancy grid not found: {path}")
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size != expected:
        raise ValueError(
            f"{path}: expected {expected} uint8 values for grid {grid}, got {raw.size}"
        )
    return raw.reshape(grid)


def _ego_vertices() -> np.ndarray:
    """Cyan wireframe box approximating ego vehicle in LiDAR coordinates.

    Box spans x[-2.0, 2.0], y[-0.9, 0.9], z[-1.6, -0.4] (metres) around the
    LiDAR origin, sampled along the 12 cuboid edges every 0.1 m.
    Label property is 255 for ego vertices (normal voxels are 0..19).
    """
    xs = np.round(np.arange(-2.0, 2.0001, 0.1), 3)
    ys = np.round(np.arange(-0.9, 0.9001, 0.1), 3)
    zs = np.round(np.arange(-1.6, -0.3999, 0.1), 3)
    x_lo, x_hi = xs[0], xs[-1]
    y_lo, y_hi = ys[0], ys[-1]
    z_lo, z_hi = zs[0], zs[-1]
    pts = []
    for x in xs:
        for y in (y_lo, y_hi):
            for z in (z_lo, z_hi):
                pts.append((x, y, z))
    for y in ys:
        for x in (x_lo, x_hi):
            for z in (z_lo, z_hi):
                pts.append((x, y, z))
    for z in zs:
        for x in (x_lo, x_hi):
            for y in (y_lo, y_hi):
                pts.append((x, y, z))
    uniq = sorted(set(pts))
    verts = np.empty(len(uniq), dtype=_BINARY_VERTEX_DTYPE)
    arr = np.asarray(uniq, dtype=np.float32)
    verts["x"] = arr[:, 0]
    verts["y"] = arr[:, 1]
    verts["z"] = arr[:, 2]
    verts["red"] = 0
    verts["green"] = 255
    verts["blue"] = 255
    verts["label"] = 255
    return verts


def _voxels_to_vertices(
    grid: np.ndarray,
    origin: Sequence[float],
    voxel_size: float,
) -> np.ndarray:
    nx, ny, nz = grid.shape
    valid = (grid > 0) & (grid < len(CLASS_COLORS_RGB))
    ix, iy, iz = np.nonzero(valid)
    labels = grid[ix, iy, iz]
    if labels.size == 0:
        return np.empty(0, dtype=_BINARY_VERTEX_DTYPE)
    rgb = CLASS_COLORS_RGB[labels]
    verts = np.empty(labels.size, dtype=_BINARY_VERTEX_DTYPE)
    verts["x"] = origin[0] + (ix.astype(np.float32) + 0.5) * voxel_size
    verts["y"] = origin[1] + (iy.astype(np.float32) + 0.5) * voxel_size
    verts["z"] = origin[2] + (iz.astype(np.float32) + 0.5) * voxel_size
    verts["red"] = rgb[:, 0]
    verts["green"] = rgb[:, 1]
    verts["blue"] = rgb[:, 2]
    verts["label"] = labels
    return verts


def _write_ply(path: Path, verts: np.ndarray, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "ply",
        f"format {'binary_little_endian' if fmt == 'binary' else 'ascii'} 1.0",
        "comment SSC-RS occupancy voxels, LiDAR frame; cyan wireframe box label=255 marks ego",
        f"element vertex {len(verts)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "property uchar label",
        "end_header",
    ]
    with path.open("wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        if fmt == "binary":
            fh.write(verts.tobytes())
        else:
            for v in verts:
                line = (
                    f"{float(v['x']):.3f} {float(v['y']):.3f} {float(v['z']):.3f} "
                    f"{int(v['red'])} {int(v['green'])} {int(v['blue'])} {int(v['label'])}\n"
                )
                fh.write(line.encode("ascii"))


def _convert_file(
    input_path: Path,
    output_path: Path,
    args: argparse.Namespace,
) -> int:
    grid = _load_grid(input_path, tuple(args.grid))
    voxel_verts = _voxels_to_vertices(grid, args.origin, args.voxel_size)
    if args.no_ego:
        verts = voxel_verts
        ego_count = 0
    else:
        ego_verts = _ego_vertices()
        verts = np.concatenate([voxel_verts, ego_verts])
        ego_count = len(ego_verts)
    _write_ply(output_path, verts, args.format)
    print(
        f"{output_path}: {len(voxel_verts)} voxel vertices + {ego_count} ego vertices "
        f"({args.format})"
    )
    return len(verts)


def _convert_fixtures(args: argparse.Namespace) -> int:
    fixtures_root = (args.fixtures_root or _default_fixtures_root()).resolve()
    out_dir = (args.out_dir or _default_out_dir()).resolve()
    if not fixtures_root.is_dir():
        raise FileNotFoundError(f"fixtures root not found: {fixtures_root}")

    if args.frames:
        frame_ids = sorted(set(args.frames))
    else:
        frame_ids = sorted(
            int(m.group(1))
            for child in fixtures_root.iterdir()
            if child.is_dir() and (m := re.fullmatch(r"frame_(\d+)", child.name))
        )
    if not frame_ids:
        raise ValueError(f"no frame_XXXXXX directories found under {fixtures_root}")

    file_map = {
        "pred": ("pred_argmax.bin", "pred"),
        "gt": ("target_labels.bin", "gt"),
    }
    total = 0
    for frame_id in frame_ids:
        frame_dir = fixtures_root / f"frame_{frame_id:06d}"
        for kind in args.kinds:
            src_name, out_prefix = file_map[kind]
            src = frame_dir / src_name
            if not src.is_file():
                print(f"[skip] {src}: not found", file=sys.stderr)
                continue
            dst = out_dir / f"{out_prefix}_{frame_id:06d}.ply"
            total += _convert_file(src, dst, args)
    print(f"done: {len(frame_ids)} frame(s), {total} total vertices -> {out_dir}")
    return 0


def _convert_raw_dir(args: argparse.Namespace) -> int:
    input_dir = args.input_dir
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input directory not found: {input_dir}")
    out_dir = (args.out_dir or _default_out_dir()).resolve()
    files = sorted(input_dir.glob(args.pattern))
    if not files:
        raise ValueError(f"no files matching {args.pattern!r} under {input_dir}")
    total = 0
    for src in files:
        dst = out_dir / f"{src.stem}.ply"
        total += _convert_file(src, dst, args)
    print(f"done: {len(files)} file(s), {total} total vertices -> {out_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    modes = sum(
        bool(x)
        for x in (
            args.input is not None,
            args.input_dir is not None,
        )
    )
    if modes > 1:
        print("error: --input and --input-dir are mutually exclusive", file=sys.stderr)
        return 2

    if args.input is not None:
        out = args.output if args.output is not None else args.input.with_suffix(".ply")
        _convert_file(args.input, out, args)
        return 0
    if args.input_dir is not None:
        return _convert_raw_dir(args)
    return _convert_fixtures(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
