#!/usr/bin/env python3
"""Check pipeline JSON and optionally resolve inputs from the application working directory."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
FILES = {"model_path", "weights_path", "pose_file", "camera_manifest", "camera_engine", "depth_engine",
         "calib_velo_to_cam", "calib_cam_to_cam", "tracks_file"}
DIRECTORIES = {"input_dir", "camera_image_dir", "depth_dir", "surface_dir"}
REQUIRED = {
    "detection_infer": ("model_path",),
    "occupancy_infer": ("model_path", "weights_path"),
    "flashocc_trt_infer": ("model_path", "camera_engine", "camera_manifest"),
    "occupancy_file_infer": ("input_dir",),
    "track_replay": ("tracks_file",),
    "gaussian_map": ("camera_manifest",),
}


def validate(config, work_dir):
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
        for key in sorted((FILES | DIRECTORIES | {"input_path"}) & params.keys()):
            if not params[key]:
                continue
            path = work_dir / params[key]
            if key in FILES:
                valid = path.is_file() and path.stat().st_size > 0
                if valid and key in {"model_path", "weights_path", "depth_engine", "camera_engine"}:
                    with path.open("rb") as stream:
                        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
                            raise ValueError(f"{name}.{key} is a Git LFS pointer, run git lfs pull")
            elif key == "input_path":
                valid = path.is_file() or (path.is_dir() and any(path.glob("*.bin")))
            else:
                valid = path.is_dir()
            if not valid:
                raise ValueError(f"{name}.{key} missing or invalid at {path.resolve()}")
    if nodes.get("source") != "bin_source" or "infer" not in nodes:
        raise ValueError("lidar_app requires source and infer entry nodes")
    downstream = {name: [] for name in nodes}
    for edge in config["edges"]:
        start, end = edge["from"], edge["to"]
        if start not in nodes or end not in nodes:
            raise ValueError(f"unknown edge endpoint {start} -> {end}")
        downstream[start].append(end)
    if "infer" not in downstream["source"]:
        raise ValueError("missing source -> infer edge")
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
    parser.add_argument("--assets", action="store_true", help="check input files and directories")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    paths = args.configs or sorted((ROOT / "config").rglob("pipeline*.json"))
    if not paths:
        parser.error("no pipeline configurations found")
    failed = 0
    for path in paths:
        try:
            validate(json.loads(path.read_text()), args.work_dir if args.assets else None)
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failed += 1
    print(f"{len(paths) - failed}/{len(paths)} pipeline configurations passed")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
