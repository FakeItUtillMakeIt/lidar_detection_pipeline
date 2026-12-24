#!/usr/bin/env python3
"""Run scene-0103 without poses and compare the result to held-out poses afterwards."""
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
SCENE = ROOT / "data/replay/fusion/scene-0103"


def verify(work):
    config = json.loads((ROOT / "config/mapping/pipeline_lidar_mapping.json").read_text())
    pose, = [n["params"] for n in config["nodes"] if n["type"] == "pose_estimator"]
    assert pose["pose_source"] == "lidar_submap" and "pose_file" not in pose
    # Keep the reference trajectory outside the application's working tree.
    work.mkdir()
    data = work.parent / "data/replay/fusion/scene-0103"
    data.mkdir(parents=True)
    for name in ("pointcloud", "cameras.json", "images"):
        (data / name).symlink_to((SCENE / name).resolve(strict=True))
    (work.parent / "model").symlink_to(ROOT / "model")
    (work / "pipeline.json").write_text(json.dumps(config))
    run = subprocess.run([BUILD / "lidar_app", "--async", "--config", "pipeline.json"],
                         cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, timeout=120)
    log = run.stdout
    if run.returncode:
        raise RuntimeError(log[-4000:])
    paired = re.findall(r"\[LocalMap\] paired frame=(\d+)", log)
    assert list(map(int, paired)) == list(range(40)), log[-2000:]
    assert log.count("pose_source=lidar_odometry degraded=0") == 40
    assert len(re.findall(r"\[PlanningLatency\] frame=", log)) == 40
    times = np.array(re.findall(r"\[Submap\].*odom_ms=([\d.]+)", log), float)
    assert len(times) == 40
    db, = (work / "out/localization").glob("*.sqlite3")
    with sqlite3.connect(db) as conn:
        poses = np.array(conn.execute("SELECT frame,x,y,z,yaw FROM poses ORDER BY frame").fetchall())
        assert conn.execute("SELECT count(*) FROM tiles").fetchone()[0] > 0
    ref = np.loadtxt(SCENE / "poses.csv")
    np.testing.assert_array_equal(poses[:, 0], ref[:, 0])
    error = poses[:, 1:4] - ref[:, [4, 8, 12]]
    yaw = poses[:, 4] - np.arctan2(ref[:, 5], ref[:, 1])
    yaw = np.degrees(np.arctan2(np.sin(yaw), np.cos(yaw)))
    xy = np.sqrt(np.mean(np.sum(error[:, :2]**2, axis=1)))
    z = np.sqrt(np.mean(error[:, 2]**2))
    heading = np.sqrt(np.mean(yaw**2))
    print(next(line for line in log.splitlines() if "[FreeView] maps=" in line))
    print(f"LiDAR odometry mean={times.mean():.2f} ms p95={np.percentile(times,95):.2f} ms")
    print(f"RMSE horizontal={xy:.3f} m vertical={z:.3f} m yaw={heading:.3f} deg")
    print(f"Final position error {error[-1]} m")
    # Regression limits for this replay only, measured without fitting a transform.
    assert xy < 1 and z < 2 and heading < 1


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        verify(Path(folder) / "build")
