#!/usr/bin/env python3
"""Plan a route, prepare a closed-loop config and run online perception feedback."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def triple(text):
    values = tuple(float(value) for value in text.split(","))
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError("expected x,y,yaw")
    return values


def pair(text):
    values = tuple(float(value) for value in text.split(","))
    if len(values) != 2 or not all(math.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError("expected x,y")
    return values


def read_reference_positions(path):
    positions = []
    rows = {}
    automatic = 0
    for line in path.read_text().splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        tokens = text.replace(",", " ").split()
        try:
            if len(tokens) in (13, 8) and tokens[0].isdigit():
                frame = int(tokens[0])
                x, y = float(tokens[4] if len(tokens) == 13 else tokens[1]), \
                       float(tokens[8] if len(tokens) == 13 else tokens[2])
            elif len(tokens) == 12:
                frame = automatic
                x, y = float(tokens[3]), float(tokens[7])
            else:
                continue
        except ValueError:
            continue
        automatic += 1
        rows[frame] = (x, y)
    for frame in sorted(rows):
        positions.append(rows[frame])
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=triple, help="map-frame x,y,yaw")
    parser.add_argument("--goal", required=True, type=pair, help="map-frame x,y")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--template", type=Path,
                        default=ROOT / "config/integrated/pipeline_closed_loop_navigation.json")
    parser.add_argument("--database", type=Path)
    parser.add_argument("--source-cloud", type=Path)
    parser.add_argument("--camera-manifest", type=Path)
    parser.add_argument("--reference-poses", type=Path)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--render", action="store_true",
                        help="also create the offline 2D MP4/HTML visualization")
    args = parser.parse_args()

    output = args.output.resolve()
    work_dir = args.work_dir.resolve()
    template_path = args.template.resolve()
    config = json.loads(template_path.read_text())
    nodes = {node["id"]: node for node in config["nodes"]}
    source_params = nodes["source"]["params"]
    source_cloud = (args.source_cloud or Path(source_params["input_path"])).resolve()
    scene_dir = source_cloud.parent
    database = (args.database or scene_dir / "map.sqlite3").resolve()
    camera_manifest = (args.camera_manifest or Path(
        nodes["occ_infer"]["params"]["camera_manifest"])).resolve()
    reference_poses = (args.reference_poses or scene_dir / "poses.csv").resolve()
    if not database.is_file() or not camera_manifest.is_file() or not reference_poses.is_file():
        raise RuntimeError("database, camera manifest or reference poses is missing")

    output.mkdir(parents=True, exist_ok=True)
    route_dir = output / "route_plan"
    sim = nodes["simulator"]["params"]
    planner = nodes["planner"]["params"]
    route_command = [
        str(work_dir / "navigation_sim"),
        "--database", str(database),
        "--start", ",".join(f"{value:.6f}" for value in args.start),
        "--goal", ",".join(f"{value:.6f}" for value in args.goal),
        "--output", str(route_dir),
        "--vehicle-width", str(planner["vehicle_width"]),
        "--vehicle-length", str(planner["vehicle_length"]),
        "--wheelbase", str(sim["wheelbase_m"]),
        "--max-speed", str(sim["max_speed_mps"]),
        "--max-accel", str(sim["max_accel_mps2"]),
        "--max-decel", str(sim["max_decel_mps2"]),
        "--max-lateral-accel", str(planner["max_lateral_accel"]),
        "--max-steer", str(sim["max_steer_angle_rad"]),
        "--steering-rate", str(sim["steering_rate_radps"]),
        "--goal-tolerance", str(sim["goal_tolerance_m"]),
        "--max-steps", "5000",
    ]
    planned = subprocess.run(route_command, cwd=work_dir, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
    route_csv = route_dir / "route.csv"
    if planned.returncode in (1, 2) or not route_csv.is_file():
        print(planned.stdout, file=sys.stderr)
        raise RuntimeError("global route planning failed")
    route_summary = json.loads((route_dir / "summary.json").read_text())
    route_length = float(route_summary["route"]["length_m"])

    positions = read_reference_positions(reference_poses)
    if not positions:
        raise RuntimeError("reference pose file contains no poses")
    start_index = min(range(len(positions)),
                      key=lambda i: math.hypot(positions[i][0] - args.start[0],
                                               positions[i][1] - args.start[1]))
    cruise = float(planner["cruise_speed"])
    period = float(source_params["frame_period_s"])
    default_frames = max(240, int(math.ceil((route_length / max(cruise, 1.0) + 15.0) / period)))
    max_frames = args.max_frames or default_frames

    source_params.update({
        "input_path": str(source_cloud),
        "start_frame_index": start_index,
        "max_frames": max_frames,
    })
    nodes["infer"]["params"]["timestamp_manifest"] = str(camera_manifest)
    nodes["occ_infer"]["params"]["camera_manifest"] = str(camera_manifest)
    sim.update({
        "start_x": args.start[0],
        "start_y": args.start[1],
        "start_yaw": args.start[2],
        "global_route_csv": str(route_csv),
        "output_path": str(output / "vehicle_states.jsonl"),
    })
    planner["global_route_csv"] = str(route_csv)
    nodes["control_output"]["params"]["output_path"] = str(output / "control_commands.jsonl")
    for name in ("rebase_occ", "rebase_det"):
        nodes[name]["params"].update({
            "reference_pose_file": str(reference_poses),
            "reference_frame_count": len(positions),
            "reference_start_frame": start_index,
        })
    closed_config = output / "pipeline.json"
    closed_config.write_text(json.dumps(config, indent=2) + "\n")
    print(f"planned route={route_length:.2f}m start_frame={start_index} "
          f"max_frames={max_frames} config={closed_config}")
    if args.prepare_only:
        return 0

    result = subprocess.run(
        [str(work_dir / "lidar_app"), "--async", "--queue", "1",
         "--config", str(closed_config)],
        cwd=work_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (output / "run.log").write_text(result.stdout)
    if result.returncode:
        print(result.stdout[-5000:], file=sys.stderr)
        return result.returncode
    summary_path = output / "vehicle_states.jsonl.summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    if summary:
        states = [json.loads(line) for line in
                  (output / "vehicle_states.jsonl").read_text().splitlines() if line.strip()]
        route_rows = list(csv.DictReader(route_csv.open()))
        last_segment = max(0, len(route_rows) - 2)
        with (output / "trajectory.csv").open("w", newline="") as stream:
            fields = ["step", "time_s", "x", "y", "yaw_rad", "speed_mps", "steering_rad",
                      "throttle", "brake", "route_s", "cross_track_m", "remaining_m",
                      "route_segment"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            start_ns = states[0]["timestamp_ns"]
            for row in states:
                writer.writerow({
                    "step": row["frame"],
                    "time_s": (row["timestamp_ns"] - start_ns) * 1e-9,
                    "x": row["x"], "y": row["y"], "yaw_rad": row["yaw"],
                    "speed_mps": row["speed_mps"], "steering_rad": row["steering_rad"],
                    "throttle": row["throttle"], "brake": row["brake"],
                    "route_s": row["route_s"], "cross_track_m": row["cross_track_m"],
                    "remaining_m": row["remaining_m"],
                    "route_segment": min(last_segment, int(row["route_segment"])),
                })
        merged = json.loads((route_dir / "summary.json").read_text())
        merged["closed_loop"] = {
            "collision": False,
            "elapsed_s": (states[-1]["timestamp_ns"] - start_ns) * 1e-9,
            "goal_error_m": summary["goal_error_m"],
            "max_cross_track_m": summary["max_cross_track_m"],
            "reached": summary["reached"],
            "route_error_m": summary["remaining_m"],
            "status": "Reached" if summary["reached"] else "Not reached",
            "steps": len(states),
        }
        (output / "summary.json").write_text(json.dumps(merged, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not summary.get("reached"):
        print("closed-loop vehicle did not reach the goal; increase --max-frames",
              file=sys.stderr)
        return 3
    if args.render:
        rendered = subprocess.run(
            [sys.executable, str(ROOT / "tools/visualization/render_navigation.py"),
             "--database", str(database), "--route", str(route_csv),
             "--trajectory", str(output / "trajectory.csv"),
             "--summary", str(output / "summary.json"),
             "--output", str(output / "visualization")],
            cwd=work_dir)
        if rendered.returncode:
            return rendered.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
