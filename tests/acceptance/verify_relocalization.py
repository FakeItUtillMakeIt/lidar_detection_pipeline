#!/usr/bin/env python3
"""Check graph closure, unseen nuScenes sweeps and an unrelated scene."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.mapping.optimize_map import find_loops, optimize, read_cloud, read_run
from tools.nuscenes.prepare_nuscenes_mini import load_table, quat_to_rot

SCENE = ROOT / "data/replay/fusion/scene-0103"


def closure(states):
    def load(i):
        return read_cloud(SCENE, i)
    assert not find_loops(states, load), "Unexpected closure on a one-way drive"
    # Reverse the order of observations on the return leg, retaining sensor heading.
    frames = list(range(15)) + list(range(13, -1, -1))
    drift = states[frames].copy()
    drift[:, :3] += np.linspace(0, 1, len(frames))[:, None] * [.36, -.24, .30]
    drift[:, 3] += np.linspace(0, .007, len(frames))

    def noisy_scan(i):
        cloud = load(frames[i])
        if i < 15:
            return cloud
        rng = np.random.default_rng(i)
        cloud = cloud[rng.random(len(cloud)) > .2]
        return cloud + rng.normal(scale=.01, size=cloud.shape)

    loops = find_loops(drift, noisy_scan)
    assert loops and all(frames[i] == frames[j] for i, j, _ in loops)
    result = optimize(drift, loops)
    end = np.linalg.norm(result[-1, :3]-result[0, :3])
    print(f"Controlled return: {len(loops)} loops, final error {end:.3f} m")
    assert end < .1


def match(database, work, scene):
    cfg = json.loads((ROOT / "config/mapping/pipeline_lidar_mapping.json").read_text())
    keep = {"source", "infer", "pose_estimator"}
    cfg["nodes"] = [n for n in cfg["nodes"] if n["id"] in keep]
    cfg["edges"] = [e for e in cfg["edges"] if {e["from"], e["to"]} <= keep]
    nodes = {n["id"]: n["params"] for n in cfg["nodes"]}
    nodes["source"]["input_path"] = str(scene / "pointcloud")
    nodes["infer"]["timestamp_manifest"] = str(scene / "cameras.json")
    nodes["pose_estimator"].update(history_database=str(database), history_clouds=str(SCENE / "pointcloud"))
    pipeline = work / "match.json"
    pipeline.write_text(json.dumps(cfg))
    result = subprocess.run([ROOT / "build/lidar_app", "--async", "--config", pipeline],
                            cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=90)
    if result.returncode:
        raise RuntimeError(result.stdout[-2000:])
    rows = re.findall(r"\[History\] frame=(\d+) matched=(\d) road=(\d+) xyz=\((.*?)\)", result.stdout)
    expected = len(json.loads((scene / "cameras.json").read_text())["frames"])
    assert [int(row[0]) for row in rows] == list(range(expected)), result.stdout[-1500:]
    return rows


def verify(database, root, other, work):
    _, states = read_run(database, SCENE)
    closure(states)
    meta = root / "v1.0-mini"
    scans = {s["token"]: s for s in load_table(meta, "sample_data") if "LIDAR_TOP" in s["filename"]}
    by_time = {s["timestamp"]: s for s in scans.values()}
    sensors = {s["token"]: s for s in load_table(meta, "calibrated_sensor")}
    frames = json.loads((SCENE / "cameras.json").read_text())["frames"]
    (work / "pointcloud").mkdir()
    samples, times = [], []
    for i, frame in enumerate(frames[:-1]):
        key = by_time[frame["lidar_timestamp"]]
        sweep = scans[key["next"]]
        assert not sweep["is_key_frame"]
        raw = np.fromfile(root / sweep["filename"], np.float32).reshape(-1, 5)
        rot = quat_to_rot(sensors[sweep["calibrated_sensor_token"]]["rotation"])
        points = raw[:, :4].copy()
        points[:, :3] = raw[:, :3] @ rot.T
        points.tofile(work / "pointcloud" / f"{i:06}.bin")
        times.append(sweep["timestamp"])
        samples.append(dict(frame_id=i, lidar_timestamp=times[-1]))
    (work / "cameras.json").write_text(json.dumps(dict(frames=samples)))
    rows = match(database, work, work)
    # Compare against the historical trajectory interpolated to the withheld timestamps.
    t = [f["lidar_timestamp"] for f in frames]
    expected = np.array([np.interp(times, t, axis) for axis in states[:, :3].T]).T
    errors = [np.linalg.norm(np.fromstring(xyz, sep=",") - expected[int(i)])
              for i, valid, _, xyz in rows if int(valid)]
    print(f"Held-out sweeps matched {len(errors)}/{len(rows)}, median discrepancy "
          f"{np.median(errors):.3f} m, road hints {sum(int(r[2]) >= 2 for r in rows)}")
    assert len(errors) >= 25 and np.median(errors) < .35 and max(errors) < 1.0
    assert sum(int(r[2]) >= 2 for r in rows) >= 15
    rows = match(database, work, other)
    assert all(int(r[1]) == int(r[2]) == 0 for r in rows)
    print(f"Unrelated drive: no matches on {len(rows)} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--root", type=Path, default=Path.home() / "dataset/nuscenes")
    parser.add_argument("--other", type=Path, default=ROOT / "data/replay/dynamic_eval/scene-0061")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        verify(args.database.resolve(), args.root.resolve(), args.other.resolve(), Path(tmp))
