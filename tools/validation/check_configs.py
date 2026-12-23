#!/usr/bin/env python3
"""Check pipeline JSON and optionally resolve inputs from the application working directory."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
MODEL_FILES = {"model_path", "weights_path", "camera_engine", "depth_engine"}
FILES = MODEL_FILES | {"timestamp_manifest", "pose_file", "camera_manifest",
         "calib_velo_to_cam", "calib_cam_to_cam", "tracks_file"}
DIRECTORIES = {"input_dir", "camera_image_dir", "depth_dir", "surface_dir"}
REQUIRED = {
    "detection_infer": ("model_path",),
    "occupancy_infer": ("model_path", "weights_path"),
    "flashocc_camera_source": ("camera_manifest",),
    "flashocc_trt_infer": ("model_path", "camera_engine"),
    "occupancy_file_infer": ("input_dir",),
    "track_replay": ("tracks_file",),
    "gaussian_map": ("camera_manifest",),
}


def validate(config, work_dir, models_only=False):
    if not config["pipeline"]["id"]:
        raise ValueError("missing pipeline.id")
    nodes = {}
    for node in config["nodes"]:
        name, kind = node["id"], node["type"]
        if not name or not kind or name in nodes:
            raise ValueError(f"empty type or missing/duplicate node id {name!r}")
        nodes[name] = kind
        params = node.get("params", {})
        if not isinstance(params, dict):
            raise ValueError(f"{name}.params must be an object")
        required = set(REQUIRED.get(kind, ()))
        if kind == "flashocc_trt_infer":
            mode = params.get("input_type", "cloud")
            if mode == "cloud":
                required.add("camera_manifest")
            elif mode != "camera" or params.get("camera_manifest"):
                raise ValueError(f"invalid camera input mode for {name}")
        if kind == "bin_source" and params.get("input_type", "bin") == "bin":
            required.add("input_path")
        if params.get("pose_source") == "external":
            required.add("pose_file")
        for key in required:
            if not params.get(key):
                raise ValueError(f"missing {name}.{key}")
        if params.get("depth_engine") and (params.get("depth_dir") or params.get("surface_dir")):
            raise ValueError(f"{name} mixes online and cached depth")
        if work_dir is None:
            continue
        keys = MODEL_FILES if models_only else FILES | DIRECTORIES | {"input_path"}
        for key in sorted(keys & params.keys()):
            if not params[key]:
                continue
            path = work_dir / params[key]
            if key in FILES:
                valid = path.is_file() and path.stat().st_size > 0
                if valid and key in MODEL_FILES:
                    with path.open("rb") as stream:
                        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
                            raise ValueError(f"{name}.{key} is a Git LFS pointer, run git lfs pull")
            elif key == "input_path":
                valid = path.is_file() or (path.is_dir() and any(path.glob("*.bin")))
            else:
                valid = path.is_dir()
            if not valid:
                hint = ", run git lfs pull" if key in MODEL_FILES else ""
                raise ValueError(f"{name}.{key} missing or invalid at {path.resolve()}{hint}")
    if nodes.get("source") not in {"bin_source", "flashocc_camera_source"} or "infer" not in nodes:
        raise ValueError("lidar_app requires source and infer entry nodes")
    camera_source = nodes["source"] == "flashocc_camera_source"
    entry = next(n for n in config["nodes"] if n["id"] == "infer")
    camera_input = (nodes["infer"] == "flashocc_trt_infer" and
                    entry.get("params", {}).get("input_type") == "camera")
    if camera_source != camera_input:
        raise ValueError("FlashOCC camera input and source must match")
    if camera_source:
        manifest = next(n["params"]["camera_manifest"] for n in config["nodes"] if n["id"] == "source")
        for n in config["nodes"]:
            if n["type"] == "gaussian_map" and (n["params"].get("geometry_source") != "occupancy"
                    or n["params"]["camera_manifest"] != manifest):
                raise ValueError("vision map requires occupancy geometry and the source camera manifest")
    downstream = {name: [] for name in nodes}
    for edge in config["edges"]:
        start, end = edge["from"], edge["to"]
        if start not in nodes or end not in nodes:
            raise ValueError(f"unknown edge endpoint {start} -> {end}")
        downstream[start].append(end)
    if "infer" not in downstream["source"]:
        raise ValueError("missing source -> infer edge")
    params = {n["id"]: n.get("params", {}) for n in config["nodes"]}
    for name, kind in nodes.items():
        if kind != "occupancy_fusion":
            continue
        inputs = [src for src, targets in downstream.items() for dst in targets if dst == name]
        expected = ["cloud_fanout", "flashocc_trt_infer"]
        if params[name].get("require_sscrs"):
            expected.append("occupancy_infer")
        if sorted(nodes[src] for src in inputs) != sorted(expected) or "infer" not in inputs:
            raise ValueError(f"{name} requires the configured occupancy branches and direct cloud")
        fanout = downstream["infer"]
        for src in inputs:
            if src == "infer":
                continue
            if src not in fanout or fanout.index(src) >= fanout.index(name):
                raise ValueError(f"{name} cloud edge must follow all inference branches")
            if nodes[src] == "flashocc_trt_infer" and (
                    params[src].get("max_camera_skew_ms", 0) <= 0 or
                    params[src]["camera_manifest"] != params["infer"].get("timestamp_manifest")):
                raise ValueError(f"{name} requires LiDAR-time camera alignment and matching manifests")
    pairs = {
        'motion_predictor': ['occupancy_instance_tracker', 'pose_estimator'],
        'static_occupancy': ['motion_predictor', 'occupancy_fusion'],
        'spacetime_planner': ['motion_predictor', 'occupancy_costmap'],
    }
    for name, kind in nodes.items():
        if kind not in pairs:
            continue
        inputs = sorted(nodes[e['from']] for e in config['edges'] if e['to']==name)
        if inputs != pairs[kind] and not (kind == 'static_occupancy'
                and inputs == ['flashocc_trt_infer', 'motion_predictor']):
            raise ValueError(f"unexpected {kind} inputs {inputs}")
    reached = set()
    pending = ["source"]
    while pending:
        name = pending.pop()
        if name not in reached:
            reached.add(name)
            pending.extend(downstream[name])
    if reached != nodes.keys():
        raise ValueError(f"unreachable nodes {sorted(nodes.keys() - reached)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="*", type=Path, help="default: all bundled pipelines")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--models-only", action="store_true",
                        help="check runtime model files without requiring scene data")
    checks.add_argument("--assets", action="store_true", help="check input files and directories")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    paths = args.configs or sorted((ROOT / "config").rglob("pipeline*.json"))
    if not paths:
        parser.error("no pipeline configurations found")
    failed = 0
    for path in paths:
        try:
            work_dir = args.work_dir if args.assets or args.models_only else None
            validate(json.loads(path.read_text()), work_dir, args.models_only)
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failed += 1
    print(f"{len(paths) - failed}/{len(paths)} pipeline configurations passed")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
