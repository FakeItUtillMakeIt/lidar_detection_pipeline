#!/usr/bin/env python3
"""Replay scene-0103 with and without motion filtering and check the saved map and exports."""
import argparse
import csv
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read_ply(path, dtype):
    with path.open("rb") as f:
        assert f.readline() == b"ply\n" and f.readline() == b"format binary_little_endian 1.0\n"
        count = int(f.readline().split()[-1])
        assert any(line == b"end_header\n" for line in f)
        assert path.stat().st_size - f.tell() == count * np.dtype(dtype).itemsize
        return np.fromfile(f, dtype)


def verify_geometry(tmp):
    raw = read_ply(tmp/"geometry.ply", "3<f4,3u1,<f4,<u4")
    surface = read_ply(tmp/"semantic_surface.ply", "3<f4,3u1,u1,<f4,<u4")
    full = read_ply(tmp/"global_map.ply", "3<f4,3u1,u1")
    supported = read_ply(tmp/"lidar_neighborhood.ply", full.dtype)
    np.testing.assert_array_equal(raw["f0"], surface["f0"])
    np.testing.assert_array_equal(raw["f2"], surface["f3"])
    np.testing.assert_array_equal(raw["f3"], surface["f4"])
    rgb = read_ply(tmp/"semantic_rgb_surface.ply", "3<f4,3u1,u1,<f4,<u4,u1")
    for field in ("f0", "f2", "f3", "f4"):
        np.testing.assert_array_equal(rgb[field], surface[field])
    assert np.isin(rgb["f5"], [0, 1]).all() and rgb["f5"].mean() > .5
    # Replaying identical input must not duplicate geometry. Each scan
    # contributes at most once per fine cell, even at negative coordinates.
    assert len(raw) and (raw["f3"] >= 2).all() and not (raw["f3"] % 2).any()
    fine = np.floor(raw["f0"].astype(float)*10).astype(int)
    assert len(np.unique(fine, axis=0)) == len(fine)
    coarse = fine // 4
    semantic = np.floor(full["f0"]/.4).astype(int)
    lo = np.minimum(coarse.min(0), semantic.min(0)) - 1
    hi = np.maximum(coarse.max(0), semantic.max(0)) + 1
    grid = np.zeros(hi-lo+1, np.uint8)
    grid[tuple((semantic-lo).T)] = full["f2"]
    np.testing.assert_array_equal(grid[tuple((coarse-lo).T)], surface["f2"])
    # Independent dense reference for this small scene, including tile seams.
    grid.fill(0)
    grid[tuple((coarse-lo).T)] = 1
    mask = np.zeros(len(full), bool)
    ijk = semantic-lo
    for i, j, k in np.ndindex(3, 3, 3):
        mask |= grid[ijk[:, 0]+i-1, ijk[:, 1]+j-1, ijk[:, 2]+k-1] != 0
    np.testing.assert_array_equal(supported, full[mask])
    assert 0 < len(supported) < len(full)
    assert cv2.imread(str(tmp/"semantic_occupancy.png")).size > 0
    print(f"Verified {len(raw)} measured points, {len(supported)} supported semantic voxels")


def verify(build, tmp):
    config = json.loads((ROOT / "config/mapping/pipeline_global_mapping.json").read_text())
    db = tmp / "test.sqlite3"
    for node in config["nodes"]:
        params = node["params"]
        if "global_map_path" in params:
            params["global_map_path"] = str(db)
        if "video_path_3d" in params:
            params["video_path_3d"] = str(tmp / "test.mp4")
    pipeline = tmp / "test.json"
    filtered = json.dumps(config)
    # First verify exact repeatability with identical raw scans. Online inference
    # can produce slightly different masks between processes.
    config["nodes"] = [n for n in config["nodes"] if n["id"] != "static_cloud"]
    config["edges"] = [e for e in config["edges"] if "static_cloud" not in (e["from"], e["to"])]
    config["edges"].append({"from": "infer", "to": "rolling"})
    pipeline.write_text(json.dumps(config))

    def replay(run):
        result = subprocess.run(["./lidar_app", "--async", "--config", str(pipeline)], cwd=build,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        log = result.stdout
        if result.returncode:
            raise RuntimeError(log[-4000:])
        match = re.search(r"\[GlobalMap\] frame=0 restored=(\d+)", log)
        assert match and (int(match[1]) > 0) == (run > 1), log[-2000:]
        paired = re.findall(r"\[LocalMap\] paired frame=(\d+)", log)
        assert sorted(map(int, paired)) == list(range(40)), paired
        print(f"Run {run} restored {match[1]} voxels and paired {len(paired)} frames")

        return log

    replay(1)
    replay(2)
    subprocess.run([sys.executable, ROOT / "tools/visualization/export_global_map.py",
                    db, "--output", tmp], check=True)
    with sqlite3.connect(db) as conn:
        poses = conn.execute("SELECT * FROM poses ORDER BY run,frame").fetchall()
        assert [(r, f) for r, f, *_ in poses] == [(r, f) for r in (1, 2) for f in range(40)]
        with (tmp / "trajectory.csv").open() as f:
            assert list(csv.reader(f))[1:] == [list(map(str, row)) for row in poses]
        res = conn.execute("SELECT res FROM metadata").fetchone()[0]
        with (tmp / "global_map.ply").open("rb") as f:
            assert f.readline() == b"ply\n" and f.readline() == b"format binary_little_endian 1.0\n"
            count = int(f.readline().split()[-1])
            assert count > 0
            assert any(line == b"end_header\n" for line in f)
            for x, y, z, data in conn.execute("SELECT x,y,z,labels FROM tiles ORDER BY x,y,z"):
                labels = np.frombuffer(data, np.uint8).reshape(32, 32, 16)
                values = labels[labels != 0]
                assert len(values) and values.min() >= 9 and values.max() <= 19
                points = np.frombuffer(f.read(16 * len(values)), dtype="3<f4,3u1,u1")
                np.testing.assert_array_equal(points["f2"], values)
                centers = (np.argwhere(labels) + [32*x, 32*y, 16*z] + .5) * res
                np.testing.assert_allclose(points["f0"], centers, atol=1e-5)
                count -= len(values)
            assert count == 0 and not f.read(1)
    assert cv2.imread(str(tmp / "global_map.png")).size > 0
    verify_geometry(tmp)

    # A third pass with filtering can only add a subset of the raw observations.
    before = read_ply(tmp/"geometry.ply", "3<f4,3u1,<f4,<u4")
    pipeline.write_text(filtered)
    log = replay(3)
    stats = re.findall(r"\[StaticCloud\] frame=(\d+) boxes=\d+ removed=(\d+) "
                       r"ground_kept=(\d+) retained=(\d+)", log)
    assert [int(row[0]) for row in stats] == list(range(40))
    assert any(int(row[1]) for row in stats) and any(int(row[2]) for row in stats)
    assert all(int(row[3]) >= int(row[2]) for row in stats)
    subprocess.run([sys.executable, ROOT / "tools/visualization/export_global_map.py",
                    db, "--output", tmp], check=True)
    after = read_ply(tmp/"geometry.ply", before.dtype)
    np.testing.assert_array_equal(before["f0"], after["f0"])
    counts = before["f3"]
    assert np.all(after["f3"] >= counts)
    delta = after["f3"] - counts
    assert np.all(delta <= counts // 2)
    assert 0 < delta.sum() < (counts // 2).sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    with tempfile.TemporaryDirectory() as folder:
        verify(parser.parse_args().build, Path(folder))
