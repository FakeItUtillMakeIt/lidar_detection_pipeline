#!/usr/bin/env python3
"""Run the online perception, planning and vehicle-feedback loop to the goal."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "config/integrated/pipeline_closed_loop_navigation.json")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    config_path = args.config.resolve()
    work_dir = args.work_dir.resolve()
    config = json.loads(config_path.read_text())
    nodes = {n["id"]: n for n in config["nodes"]}
    frames = nodes["source"]["params"]["max_frames"]
    state_path = work_dir / nodes["simulator"]["params"]["output_path"]
    control_path = work_dir / nodes["control_output"]["params"]["output_path"]

    result = subprocess.run(
        [str(work_dir / "lidar_app"), "--async", "--queue", "1",
         "--config", str(config_path)],
        cwd=work_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=args.timeout)
    if result.returncode:
        print(result.stdout[-5000:], file=sys.stderr)
        raise RuntimeError("closed-loop online navigation failed")

    states = [json.loads(line) for line in state_path.read_text().splitlines() if line.strip()]
    controls = [json.loads(line) for line in control_path.read_text().splitlines()
                if line.strip()]
    assert len(states) == frames, f"expected {frames} vehicle states, got {len(states)}"
    assert [row["frame"] for row in states] == list(range(frames)), "non-monotonic state frames"
    assert len(controls) == frames, f"expected {frames} commands, got {len(controls)}"
    for row in states:
        for key in ("x", "y", "yaw", "speed_mps", "steering_rad", "remaining_m",
                    "cross_track_m", "goal_error_m"):
            assert finite(row[key]), f"state frame {row['frame']} has invalid {key}"
    for row in controls:
        for key in ("throttle", "brake", "steering", "current_speed_mps", "target_speed_mps"):
            assert finite(row[key]), f"control frame {row['frame']} has invalid {key}"

    reached = next((row for row in states if row["reached"]), None)
    assert reached, "simulated vehicle did not reach the configured goal"
    vehicle = nodes["simulator"]["params"]
    planner = nodes["planner"]["params"]
    final = states[-1]
    tolerance = vehicle["goal_tolerance_m"]
    assert final["reached"], f"goal report disappeared at final frame {final['frame']}"
    assert final["speed_mps"] <= vehicle["stopped_speed_mps"] + 1e-4
    assert final["remaining_m"] <= tolerance + 1e-4
    assert final["goal_error_m"] <= tolerance + 1e-4
    corridor = planner["half_corridor"] - planner["vehicle_width"] * 0.5
    max_cross = max(abs(row["cross_track_m"]) for row in states)
    assert max_cross <= corridor + 1e-3, f"cross-track {max_cross:.3f} exceeds {corridor:.3f}"

    flashocc = len(re.findall(r"\[FlashOCC\] frame=", result.stdout))
    pointpillars = len(re.findall(r"\[PointPillars\] frame=", result.stdout))
    rebases = re.findall(r"\[FrameRebase\] paired=(\d+)", result.stdout)
    assert flashocc == frames, f"FlashOCC processed {flashocc}/{frames} frames"
    assert pointpillars == frames, f"PointPillars processed {pointpillars}/{frames} frames"
    assert len(rebases) == 2 and all(int(value) == frames for value in rebases), (
        f"frame rebase counts {rebases}, expected two {frames}-frame branches")

    print(f"closed-loop navigation passed: frames={frames} reached_frame={reached['frame']} "
          f"max_speed={max(row['speed_mps'] for row in states):.2f}m/s "
          f"max_cross_track={max_cross:.2f}m final_error={final['goal_error_m']:.2f}m "
          f"flashocc={flashocc} pointpillars={pointpillars}")


if __name__ == "__main__":
    main()
