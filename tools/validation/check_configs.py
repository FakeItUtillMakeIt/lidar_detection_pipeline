#!/usr/bin/env python3
"""Check pipeline JSON and optionally resolve inputs from the application working directory."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
MODEL_FILES = {"model_path", "weights_path", "camera_engine", "depth_engine"}
FILES = MODEL_FILES | {"history_database", "timestamp_manifest", "pose_file", "camera_manifest",
         "calib_velo_to_cam", "calib_cam_to_cam", "tracks_file",
         "view3d_navigation_route", "view3d_navigation_trajectory",
         "view3d_navigation_summary", "view3d_navigation_local_plans", "global_route_csv",
         "reference_pose_file"}
DIRECTORIES = {"history_clouds", "input_dir", "camera_image_dir", "depth_dir", "surface_dir"}
REQUIRED = {
    "detection_infer": ("model_path",),
    "occupancy_infer": ("model_path", "weights_path"),
    "flashocc_camera_source": ("camera_manifest",),
    "flashocc_trt_infer": ("model_path", "camera_engine"),
    "occupancy_file_infer": ("input_dir",),
    "track_replay": ("tracks_file",),
    "gaussian_map": ("camera_manifest",),
    "control_output": ("output_path",),
    "closed_loop_source": ("input_path",),
    "frame_rebase": ("reference_pose_file",),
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
        if kind == "closed_loop_source":
            required.add("input_path")
        if "history_database" in params or "history_clouds" in params:
            if kind != "pose_estimator" or params.get("pose_source") != "lidar_submap":
                raise ValueError(f"{name} history requires lidar_submap")
            required.update(("history_database", "history_clouds"))
        if params.get("pose_source") == "external":
            required.add("pose_file")
        for key in required:
            if not params.get(key):
                raise ValueError(f"missing {name}.{key}")
        if kind == "gaussian_map":
            dense = params.get("dense_splat_budget", 0)
            keys = params.get("dense_keyframes", 0)
            if (type(dense) is not int or not 0 <= dense <= 200000 or
                    type(keys) is not int or not 0 <= keys <= 10 or (keys and not dense) or
                    (dense and not params.get("surface_constraints"))):
                raise ValueError(f"{name} invalid dense Gaussian configuration")
            frames = params.get("vehicle_texture_frames", 0)
            if type(frames) is not int or not 0 <= frames <= 10 or (
                    frames and not (params.get("surface_constraints") and params.get("use_tracks"))):
                raise ValueError(f"{name} invalid vehicle_texture_frames or missing constraints/tracks")
        if kind == "gaussian_map" and params.get("surface_constraints") and (
                not params.get("depth_engine") or not params.get("textured_surfaces") or
                params.get("geometry_source", "lidar") != "lidar"):
            raise ValueError(f"{name} surface_constraints requires textured LiDAR and online depth")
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
    if nodes.get("source") not in {"bin_source", "flashocc_camera_source", "closed_loop_source"} or "infer" not in nodes:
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
        overlap = params[name].get("overlap_sscrs", False)
        if overlap and not params[name].get("require_sscrs"):
            raise ValueError(f"{name} overlap requires SSC-RS")
        for src in inputs:
            if src == "infer":
                continue
            after_cloud = overlap and nodes[src] == "occupancy_infer"
            if src not in fanout or (fanout.index(src) > fanout.index(name)) != after_cloud:
                raise ValueError(f"{name} invalid cloud and inference order for {src}")
            if nodes[src] == "flashocc_trt_infer" and (
                    params[src].get("max_camera_skew_ms", 0) <= 0 or
                    params[src]["camera_manifest"] != params["infer"].get("timestamp_manifest")):
                raise ValueError(f"{name} requires LiDAR-time camera alignment and matching manifests")
    pairs = {
        'instance_fusion': [['detection_infer', 'occupancy_instance_extractor'],
                            ['frame_rebase', 'occupancy_instance_extractor']],
        'motion_predictor': [['occupancy_instance_tracker', 'pose_estimator'],
                             ['occupancy_instance_tracker', 'vehicle_simulator']],
        'static_cloud': [['cloud_fanout', 'motion_predictor']],
        'static_occupancy': [['motion_predictor', 'occupancy_fusion'],
                             ['frame_rebase', 'motion_predictor']],
        'spacetime_planner': [['motion_predictor', 'occupancy_costmap']],
    }
    for name, kind in nodes.items():
        if kind == "pose_estimator" and params[name].get("pose_source") == "lidar_submap":
            inputs = [nodes[e["from"]] for e in config["edges"] if e["to"] == name]
            if inputs != ["cloud_fanout"] or params[name].get("pose_file"):
                raise ValueError(f"{name} requires direct LiDAR scans without external poses")
        if kind == "temporal_occupancy_map" and params[name].get("lidar_geometry"):
            if not params[name].get("global_map_path") or params[name].get("resolution") != .4:
                raise ValueError(f"{name} needs a 0.4 m global map")
        if kind == "temporal_occupancy_map":
            optimize = params[name].get("optimize_splats", False)
            if type(optimize) is not bool or (optimize and not (
                    params[name].get("online_rgb") and params[name].get("surface_budget", 0) > 0)):
                raise ValueError(f"{name} optimize_splats requires online_rgb and a positive surface_budget")
            fit = params[name].get("photometric_fit", False)
            if type(fit) is not bool or (fit and not optimize):
                raise ValueError(f"{name} photometric_fit requires optimize_splats")
            keys = params[name].get("photometric_keyframes", 0)
            if type(keys) is not int or not 0 <= keys <= 10 or (keys and not fit):
                raise ValueError(f"{name} photometric_keyframes requires 0..10 and photometric_fit")
            gpu = params[name].get("photometric_cuda", False)
            if type(gpu) is not bool or (gpu and not fit):
                raise ValueError(f"{name} photometric_cuda requires photometric_fit")
            reference = params[name].get("photometric_reference", False)
            if type(reference) is not bool or (reference and not fit):
                raise ValueError(f"{name} photometric_reference requires photometric_fit")
            limit = params[name].get("texture_keyframes", 0)
            if type(limit) is not int or not 0 <= limit <= 8 or (limit and not params[name].get("online_rgb")):
                raise ValueError(f"{name} needs texture_keyframes in 0..8 and online_rgb when enabled")
        if kind == "temporal_occupancy_map" and params[name].get("online_rgb"):
            cfg = params[name]
            if (not cfg.get("lidar_geometry") or cfg.get("enable_color") or
                    not 0 <= cfg.get("surface_budget", 0) <= 500000 or
                    not any(nodes[src] == "flashocc_trt_infer" and params[src].get("share_images")
                            and params[src].get("camera_manifest") == cfg.get("camera_manifest")
                            for src in downstream["infer"])):
                raise ValueError(f"{name} needs measured geometry and shared aligned camera images")
        if kind == "static_cloud":
            if name not in downstream["infer"] or not downstream[name] or any(
                    nodes[dst] != "temporal_occupancy_map" or not params[dst].get("lidar_geometry")
                    for dst in downstream[name]):
                raise ValueError(f"{name} must only filter the mapping branch")
        if kind == "temporal_occupancy_map" and "global_map_path" in params[name]:
            cfg = params[name]
            poses = [e["from"] for e in config["edges"] if e["to"] == name
                     and nodes[e["from"]] == "pose_estimator"]
            sessions = str(cfg.get("global_map_path", "")).count("{session}")
            source = "lidar_submap" if sessions else "external"
            if (sessions > 1 or not all(isinstance(cfg.get(k), str) and cfg[k].strip()
                        for k in ("global_map_path", "map_frame"))
                    or not cfg.get("fused_static") or cfg.get("enable_color")
                    or not cfg.get("resolution", 0) > 0 or len(poses) != 1
                    or params[poses[0]].get("pose_source") != source):
                raise ValueError(f"{name} requires global map path, frame, positive resolution, "
                                 f"static fusion without color and {source} poses")
        if kind == "temporal_occupancy_map" and params[name].get("fused_static"):
            inputs = sorted(nodes[e["from"]] for e in config["edges"] if e["to"] == name)
            expected = ["occupancy_fusion", "pose_estimator"]
            if params[name].get("lidar_geometry"):
                expected.append("static_cloud" if "static_cloud" in inputs else "cloud_fanout")
                expected.sort()
            if inputs != expected:
                raise ValueError(f"{name} needs raw fusion evidence and the same frame's pose")
        if kind == "free_view_visualizer" and params[name].get("view3d_local_map"):
            inputs = [nodes[e["from"]] for e in config["edges"] if e["to"] == name]
            if (inputs.count("gaussian_map") != 1 or inputs.count("temporal_occupancy_map") != 1
                    or params[name].get("view3d_renderer") != "gaussian"):
                raise ValueError(f"{name} needs one Gaussian and one temporal map for the inset")
        if kind == "spacetime_planner":
            recording = params[name].get("record_perception", "")
            frame = params[name].get("record_frame", "")
            if not isinstance(recording, str) or not isinstance(frame, str) or (recording and not frame):
                raise ValueError(f"{name} perception recording requires a map frame")
        if kind == "free_view_visualizer":
            route = params[name].get("view3d_navigation_route", "")
            trajectory = params[name].get("view3d_navigation_trajectory", "")
            local = params[name].get("view3d_navigation_local_plans", "")
            if not isinstance(local, str) or (local and not route):
                raise ValueError(f"{name} local plans require navigation route and trajectory")
            overlay = params[name].get("view3d_navigation_overlay", True)
            if (not isinstance(route, str) or not isinstance(trajectory, str)
                    or type(overlay) is not bool or bool(route) != bool(trajectory)):
                raise ValueError(f"{name} navigation overlay requires route and trajectory CSV")
            simulation = params[name].get("view3d_navigation_simulation", False)
            if type(simulation) is not bool:
                raise ValueError(f"{name} view3d_navigation_simulation must be boolean")
            if simulation and (not overlay or not route or not trajectory or
                    params[name].get("view3d_renderer", "raycast") != "gaussian" or
                    params[name].get("view3d_mode", "follow") != "follow" or
                    params[name].get("view3d_interactive", False) is not False or
                    type(params[name].get("view3d_render_hz", 0)) not in (int, float) or
                    params[name].get("view3d_render_hz", 0) != 0):
                raise ValueError(
                    f"{name} simulation requires offline Gaussian follow navigation with render_hz=0")
        if kind == "pid_controller":
            cfg = params[name]
            if "require_pose" in cfg and type(cfg["require_pose"]) is not bool:
                raise ValueError(f"{name}.require_pose must be boolean")
            for key, high in (("max_speed_mps", 60), ("max_plan_latency_ms", 5000),
                              ("watchdog_timeout_ms", 5000), ("watchdog_interval_ms", 1000)):
                if key not in cfg:
                    continue
                value = cfg[key]
                if type(value) not in (int, float):
                    raise ValueError(f"{name}.{key} must be a number")
                if (value <= 0 if key == "max_speed_mps" else value < 0) or value > high:
                    raise ValueError(f"{name}.{key} is outside its supported range")
            interval = cfg.get("watchdog_interval_ms", 100)
            timeout = cfg.get("watchdog_timeout_ms", 0)
            if timeout and interval < 10:
                raise ValueError(f"{name}.watchdog_interval_ms must be at least 10")
            if cfg.get("require_pose", False):
                inputs = [nodes[e["from"]] for e in config["edges"] if e["to"] == name]
                if not ({"pose_estimator", "vehicle_simulator"} & set(inputs)) or not any(
                        kind in ("spacetime_planner", "astar_planner",
                                 "potential_field_planner") for kind in inputs):
                    raise ValueError(f"{name} require_pose needs pose_estimator or vehicle_simulator and a planner")
        if kind == "control_output":
            cfg = params[name]
            if not isinstance(cfg.get("output_path"), str) or not cfg["output_path"]:
                raise ValueError(f"{name}.output_path must be a nonempty string")
            inputs = [nodes[e["from"]] for e in config["edges"] if e["to"] == name]
            if inputs != ["pid_controller"]:
                raise ValueError(f"{name} expects one pid_controller input")
        if kind == "occupancy_instance_tracker":
            inputs = sorted(nodes[e["from"]] for e in config["edges"] if e["to"] == name)
            if inputs not in (["occupancy_instance_extractor", "pose_estimator"],
                              ["instance_fusion", "pose_estimator"],
                              ["instance_fusion", "vehicle_simulator"]):
                raise ValueError(f"unexpected {kind} inputs {inputs}")
        if kind == "frame_rebase":
            inputs = sorted(nodes[e["from"]] for e in config["edges"] if e["to"] == name)
            if inputs not in (["occupancy_fusion", "vehicle_simulator"],
                              ["detection_infer", "vehicle_simulator"]):
                raise ValueError(f"unexpected {kind} inputs {inputs}")
        if kind == "instance_fusion":
            detectors = [src for src in downstream if name in downstream[src] and nodes[src] == "detection_infer"]
            if (nodes["infer"] != "cloud_fanout" or not params["infer"].get("timestamp_manifest") or
                    any(src not in downstream["infer"] for src in detectors)):
                raise ValueError(f"{name} requires timestamped LiDAR detection")
            scores = params[name].get("min_scores", [.65, .2, .45])
            if not isinstance(scores, list) or len(scores) != 3 or not all(
                    type(t) in (int, float) and 0 < t <= 1 for t in scores):
                raise ValueError(f"{name} requires three class thresholds in (0, 1]")
        if kind not in pairs:
            continue
        inputs = sorted(nodes[e['from']] for e in config['edges'] if e['to']==name)
        if inputs not in pairs[kind] and not (kind == 'static_occupancy'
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
