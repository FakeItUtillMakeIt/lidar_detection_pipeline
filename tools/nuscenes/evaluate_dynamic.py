"""Replay identical LiDAR-time frames with selectable inputs, then score against held-out annotations."""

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


def replay(build, source, directory, mode, compare=False):
    preset = mode if mode in ("detection", "detection_fast") else "planning"
    cfg = json.loads((ROOT / f"config/integrated/pipeline_dynamic_{preset}.json").read_text())
    nodes = {n["id"]: n for n in cfg["nodes"]}
    # Exclude rendering and depth. Vision uses the same LiDAR time reference,
    # but point coordinates never enter inference or planning in that mode.
    remove = {"map_vis", "map"}
    if mode == "adaptive":
        nodes["instances"]["params"]["adaptive"] = True
    if mode in ("vision", "raw"):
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
            if isinstance(v, str) and v.startswith("../data/replay/fusion/scene-0103/"):
                n["params"][k] = str(source / Path(v).name)
    directory.mkdir(parents=True, exist_ok=True)
    observations = directory / "observations.jsonl"
    nodes["prediction"]["params"]["evaluation_file"] = str(observations)
    if compare:
        # Both trackers see clones of the exact same boxes and poses. Only the
        # configured tracker drives the planner. The second branch is a metric sink.
        baseline = directory / "reference.jsonl"
        cfg["nodes"].extend(
            [
                {
                    "id": "reference_tracker",
                    "type": "occupancy_instance_tracker",
                    "params": dict(nodes["instance_tracks"]["params"], motion_association=False),
                },
                {
                    "id": "reference_predictor",
                    "type": "motion_predictor",
                    "params": dict(
                        nodes["prediction"]["params"], stable_motion=False, evaluation_file=str(baseline)
                    ),
                },
            ]
        )
        cfg["edges"].extend(
            [
                {"from": "objects", "to": "reference_tracker"},
                {"from": "pose_estimator", "to": "reference_tracker"},
                {"from": "reference_tracker", "to": "reference_predictor"},
                {"from": "pose_estimator", "to": "reference_predictor"},
            ]
        )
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
    log_text = log.read_text()
    plans = re.findall(
        r"\[SpaceTime\] frame=(\d+) status=(.*?) points=\d+ .*?plan_ms=([\d.]+)", log_text
    )
    expected = list(range(len(json.loads((source / "cameras.json").read_text())["frames"])))
    if not expected or [x["frame"] for x in rows] != expected or [int(p[0]) for p in plans] != expected:
        raise RuntimeError(f"Missing or out-of-order result. See {log}")
    reference = None
    if compare:
        reference = [json.loads(line) for line in baseline.read_text().splitlines()]

        def inputs(row):
            fields = ("class", "center", "extent", "yaw", "pillar_supported")
            boxes = [tuple(b[k] for k in fields) for b in row["objects"]]
            return row["frame"], row["time"], row["dt"], row["steps"], boxes

        if list(map(inputs, rows)) != list(map(inputs, reference)):
            raise RuntimeError(f"Tracking branches saw different observations. See {log}")
    timings = {}
    for key in ("extract_ms", "detect_ms", "merge_ms", "track_ms"):
        times = [float(v) for v in re.findall(rf"\b{key}=([\d.]+)", log_text)]
        if compare and key == "track_ms":
            if len(times) != 2 * len(rows):
                raise RuntimeError("Missing paired tracking timings")
            # Node dispatch follows the edge order above.
            timings["reference_track_ms"] = round(float(np.mean(times[1::2])), 3)
            times = times[::2]
        if times or key in ("extract_ms", "track_ms") or preset != "planning":
            if len(times) != len(rows):
                raise RuntimeError(f"Missing {key} observations")
            timings[key] = round(float(np.mean(times)), 3)
    return rows, plans, timings, reference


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
    groups = {
        k: dict.fromkeys(("targets", "detections", "matches"), 0)
        for k in ("vehicle", "pedestrian", "two_wheeler", "corridor")
    }

    def count(metric, label, pos):
        groups[("vehicle", "pedestrian", "two_wheeler")[label]][metric] += 1
        if 0 <= pos[0] <= 24 and abs(pos[1]) <= 4.5:
            groups["corridor"][metric] += 1

    previous = {}
    parked = []
    all_final = []
    moving_targets = moving_forecasts = transfers = 0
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
        active = [b["id"] for b in objects if b["id"] >= 0]
        if len(set(active)) != len(active):
            raise ValueError(f"Duplicate track ID in frame {i}")
        for label, pos in targets.values():
            count("targets", label, pos)
        for obj in objects:
            count("detections", obj["class"], obj["center"])
        detected += len(objects)
        truth_count += len(targets)
        candidates = sorted(
            (np.linalg.norm(pos - b["center"]), key, j)
            for key, (category, pos) in targets.items()
            for j, b in enumerate(objects)
            if b["class"] == category
        )
        current, used = {}, set()
        owner = {track: key for key, track in previous.items() if track >= 0}
        for distance, key, j in candidates:
            if distance > 2 or key in current or j in used:
                continue
            obj = objects[j]
            count("matches", *targets[key])
            matches += 1
            used.add(j)
            current[key] = obj["id"]
            switches += int(key in previous and previous[key] != obj["id"])
            transfers += int(obj["id"] in owner and owner[obj["id"]] != key)
            pred = np.asarray(obj["forecast"])
            predicted = bool(len(pred))
            # Measure the same population in both branches. A target without
            # a forecast is treated as stationary at its observed center.
            if not predicted:
                pred = np.tile(obj["center"], (rows[i]["steps"] + 1, 1))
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
                    all_final.append(float(sample[-1]))
                    moved = np.linalg.norm(xy(future[key][1]) - targets[key][1]) >= 1
                    moving_targets += int(moved)
                    moving_forecasts += int(moved and predicted)
                    if not predicted:
                        break
                    errors.append(float(np.mean(sample)))
                    final.append(float(sample[-1]))
                    if not moved:
                        parked.append(float(sample[-1]))
                    break
        previous = current
    stats = {
        "frames": len(rows),
        "id_transfers": transfers,
        "moving_targets": moving_targets,
        "moving_forecasts": moving_forecasts,
        "eligible": len(all_final),
        "matched_fde_m": round(float(np.mean(all_final)), 3) if all_final else None,
        "groups": groups,
        "low_displacement_forecasts": len(parked),
        "low_displacement_fde_m": round(float(np.mean(parked)), 3) if parked else None,
        "matches": matches,
        "detections": detected,
        "targets": truth_count,
        "precision": round(matches / max(1, detected), 4),
        "recall": round(matches / max(1, truth_count), 4),
        "id_switches": switches,
        "predictions": len(final),
        "ade_m": round(float(np.mean(errors)), 3) if errors else None,
        "fde_m": round(float(np.mean(final)), 3) if final else None,
    }
    if plans is None:
        return stats
    return {
        **stats,
        "progress": sum(p[1] == "Progress" for p in plans),
        "stop": sum(p[1] == "Stop" for p in plans),
        "infeasible": sum(p[1] == "No feasible profile" for p in plans),
        "plan_p95_ms": round(float(np.percentile([float(p[2]) for p in plans], 95)), 3),
    }


def tracking_totals(rows):
    """Combine counts and weight each error by its own population."""
    keys = (
        "frames",
        "id_switches",
        "id_transfers",
        "predictions",
        "low_displacement_forecasts",
        "moving_targets",
        "moving_forecasts",
        "eligible",
    )
    totals = {key: sum(row[key] for row in rows) for key in keys}
    for key, count in (
        ("ade_m", "predictions"),
        ("fde_m", "predictions"),
        ("matched_fde_m", "eligible"),
    ):
        weighted = sum(row[key] * row[count] for row in rows if row[count])
        totals[key] = round(weighted / totals[count], 3) if totals[count] else None
    return totals


def summarize_tracking(results):
    comparison = {}
    for mode in next(iter(results.values())):
        rows = [scene[mode] for scene in results.values()]
        comparison[mode] = {
            "reference": tracking_totals([row["reference"] for row in rows]),
            "configured": tracking_totals(rows),
        }
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="+", type=Path, help="Prepared scene directories")
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--root", type=Path, default=Path.home() / "dataset/nuscenes")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["vision", "raw", "sscrs", "adaptive", "detection", "detection_fast"],
        default=["vision", "raw", "sscrs"],
    )
    parser.add_argument("--output", type=Path, help="Directory for run logs and summary")
    parser.add_argument(
        "--compare-tracking",
        action="store_true",
        help="Run the previous tracker and predictor on identical fused detections",
    )
    args = parser.parse_args()
    if args.compare_tracking and set(args.modes) - {"detection", "detection_fast"}:
        parser.error("--compare-tracking requires --modes detection and/or detection_fast")
    sources = {s.name: s.resolve() for s in args.scenes}
    results = {}
    output = args.output.resolve() if args.output else args.build.resolve() / "out/dynamic_metrics"
    for name, frames in truth(args.root, sources):
        results[name] = {}
        for mode in args.modes:
            rows, plans, timings, reference = replay(
                args.build.resolve(), sources[name], output / name / mode, mode, args.compare_tracking
            )
            results[name][mode] = score(rows, plans, frames)
            results[name][mode]["mean_ms"] = timings
            if reference is not None:
                results[name][mode]["reference"] = score(reference, None, frames)
            print(name, mode, results[name][mode], flush=True)
    if results.keys() != sources.keys():
        raise ValueError(f"Unknown scenes {sources.keys() - results.keys()}")
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    if args.compare_tracking:
        totals = summarize_tracking(results)
        (output / "tracking_summary.json").write_text(json.dumps(totals, indent=2) + "\n")
        print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
