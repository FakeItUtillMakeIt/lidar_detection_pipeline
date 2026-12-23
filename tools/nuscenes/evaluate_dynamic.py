"""Replay identical LiDAR-time frames in three modes, then score against held-out annotations."""

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from prepare_nuscenes_mini import (
    LIDAR_SENSOR,
    build_sample_data_map,
    find_meta_dir,
    invert_rigid,
    load_table,
    make_transform,
    sample_chain,
)

ROOT = Path(__file__).resolve().parents[2]


def replay(build, source, directory, mode):
    cfg = json.loads((ROOT / "config/integrated/pipeline_dynamic_planning.json").read_text())
    nodes = {n["id"]: n for n in cfg["nodes"]}
    # Exclude rendering and depth. Vision uses the same LiDAR time reference,
    # but point coordinates never enter inference or planning in that mode.
    remove = {"map_vis", "map"}
    if mode != "sscrs":
        remove.add("sscrs")
        nodes["fusion"]["params"]["require_sscrs"] = False
    if mode == "vision":
        remove.add("fusion")
        for edge in cfg["edges"]:
            if edge["from"] == "fusion":
                edge["from"] = "occ_infer"
    cfg["nodes"] = [n for k, n in nodes.items() if k not in remove]
    cfg["edges"] = [e for e in cfg["edges"] if not remove.intersection(e.values())]
    for n in cfg["nodes"]:
        for k, v in n["params"].items():
            if isinstance(v, str) and v.startswith("./out/fusion/scene-0103/"):
                n["params"][k] = str(source / Path(v).name)
    directory.mkdir(parents=True, exist_ok=True)
    observations = directory / "observations.jsonl"
    nodes["prediction"]["params"]["evaluation_file"] = str(observations)
    path = directory / "pipeline.json"
    path.write_text(json.dumps(cfg, indent=2))
    log = directory / "run.log"
    with log.open("w") as out:
        subprocess.run(
            [str(build / "lidar_app"), "--config", str(path), "--async"],
            cwd=build,
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )
    rows = [json.loads(line) for line in observations.read_text().splitlines()]
    plans = re.findall(
        r"\[SpaceTime\] frame=(\d+) status=(.*?) points=\d+ .*?plan_ms=([\d.]+)", log.read_text()
    )
    expected = list(range(len(json.loads((source / "cameras.json").read_text())["frames"])))
    if not expected or [x["frame"] for x in rows] != expected or [int(p[0]) for p in plans] != expected:
        raise RuntimeError(f"Missing or out-of-order result. See {log}")
    return rows, plans


def truth(root, scenes):
    meta = find_meta_dir(root)

    def index(name):
        return {r["token"]: r for r in load_table(meta, name)}

    samples, poses, sensors = index("sample"), index("ego_pose"), index("calibrated_sensor")
    data = build_sample_data_map(
        load_table(meta, "sample_data"), list(sensors.values()), load_table(meta, "sensor")
    )
    instances, categories = index("instance"), index("category")
    by_sample = defaultdict(dict)
    for ann in load_table(meta, "sample_annotation"):
        key = ann["instance_token"]
        name = categories[instances[key]["category_token"]]["name"]
        if name.startswith("human.pedestrian."):
            group = 1
        elif name in ("vehicle.bicycle", "vehicle.motorcycle"):
            group = 2
        elif name.startswith("vehicle."):
            group = 0
        else:
            continue
        by_sample[ann["sample_token"]][key] = (group, np.array(ann["translation"]))
    for scene in load_table(meta, "scene"):
        if scene["name"] not in scenes:
            continue
        frames = []
        for token in sample_chain(samples, scene):
            scan = data[token][LIDAR_SENSOR]
            pose = poses[scan["ego_pose_token"]]
            world = make_transform(pose["rotation"], pose["translation"])
            world[:3, 3] += world[:3, :3] @ sensors[scan["calibrated_sensor_token"]]["translation"]
            frames.append((scan["timestamp"] * 1000, invert_rigid(world), by_sample[token]))
        yield scene["name"], frames


def score(rows, plans, frames):
    matches = detected = truth_count = switches = 0
    errors, final = [], []
    previous = {}
    for i, (ns, local, boxes) in enumerate(frames):
        if rows[i]["time"] != ns:
            raise ValueError("Ground truth timestamp mismatch")

        def xy(point, local=local):
            return local[:2, :3] @ point + local[:2, 3]

        targets = {
            k: (label, xy(center))
            for k, (label, center) in boxes.items()
            if np.linalg.norm(xy(center)) <= 40
        }
        objects = rows[i]["objects"]
        detected += len(objects)
        truth_count += len(targets)
        candidates = sorted(
            (np.linalg.norm(pos - b["center"]), key, j)
            for key, (category, pos) in targets.items()
            for j, b in enumerate(objects)
            if b["class"] == category
        )
        current, used = {}, set()
        for distance, key, j in candidates:
            if distance > 2 or key in current or j in used:
                continue
            obj = objects[j]
            matches += 1
            used.add(j)
            current[key] = obj["id"]
            switches += int(key in previous and previous[key] != obj["id"])
            pred = np.asarray(obj["forecast"])
            if not len(pred):
                continue
            # Interpolate the forecast at actual keyframe times. Compare all
            # samples in the original LiDAR frame, without moving the ego twice.
            times = np.arange(len(pred)) * rows[i]["dt"]
            sample = []
            for t, _, future in frames[i + 1 :]:
                dt = (t - ns) * 1e-9
                if dt > times[-1] + 0.05 or key not in future:
                    break
                estimate = [np.interp(dt, times, axis) for axis in pred.T]
                sample.append(np.linalg.norm(estimate - xy(future[key][1])))
                if abs(dt - times[-1]) <= 0.05:
                    errors.append(float(np.mean(sample)))
                    final.append(float(sample[-1]))
                    break
        previous = current
    return {
        "frames": len(rows),
        "matches": matches,
        "detections": detected,
        "targets": truth_count,
        "precision": round(matches / max(1, detected), 4),
        "recall": round(matches / max(1, truth_count), 4),
        "id_switches": switches,
        "predictions": len(final),
        "ade_m": round(float(np.mean(errors)), 3) if errors else None,
        "fde_m": round(float(np.mean(final)), 3) if final else None,
        "progress": sum(p[1] == "Progress" for p in plans),
        "stop": sum(p[1] == "Stop" for p in plans),
        "infeasible": sum(p[1] == "No feasible profile" for p in plans),
        "plan_p95_ms": round(float(np.percentile([float(p[2]) for p in plans], 95)), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="+", type=Path, help="Prepared scene directories")
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--root", type=Path, default=Path.home() / "dataset/nuscenes")
    parser.add_argument(
        "--modes", nargs="+", choices=["vision", "raw", "sscrs"], default=["vision", "raw", "sscrs"]
    )
    args = parser.parse_args()
    sources = {s.name: s.resolve() for s in args.scenes}
    results = {}
    output = args.build.resolve() / "out/dynamic_metrics"
    for name, frames in truth(args.root, sources):
        results[name] = {}
        for mode in args.modes:
            rows, plans = replay(args.build.resolve(), sources[name], output / name / mode, mode)
            results[name][mode] = score(rows, plans, frames)
            print(name, mode, results[name][mode], flush=True)
    if results.keys() != sources.keys():
        raise ValueError(f"Unknown scenes {sources.keys() - results.keys()}")
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
