#!/usr/bin/env python3
"""Replay scene-0103 twice in separate processes and check the saved map and exports."""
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
    pipeline.write_text(json.dumps(config))
    for run in (1, 2):
        result = subprocess.run(["./lidar_app", "--async", "--config", str(pipeline)], cwd=build,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        log = result.stdout
        if result.returncode:
            raise RuntimeError(log[-4000:])
        match = re.search(r"\[GlobalMap\] frame=0 restored=(\d+)", log)
        assert match and (int(match[1]) > 0) == (run == 2), log[-2000:]
        paired = re.findall(r"\[LocalMap\] paired frame=(\d+)", log)
        assert sorted(map(int, paired)) == list(range(40)), paired
        print(f"Run {run} restored {match[1]} voxels and paired {len(paired)} frames")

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    with tempfile.TemporaryDirectory() as folder:
        verify(parser.parse_args().build, Path(folder))
