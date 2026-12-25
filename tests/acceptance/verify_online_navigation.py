#!/usr/bin/env python3
"""Run the online navigation pipeline and validate its control contract."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "config/integrated/pipeline_online_navigation.json")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    nodes = {node["id"]: node for node in config["nodes"]}
    output_node = nodes["control_output"]["params"]
    output_path = args.work_dir / output_node["output_path"]
    summary_path = args.work_dir / output_node.get(
        "summary_path", output_node["output_path"] + ".summary.json")
    manifest_path = args.work_dir / nodes["infer"]["params"]["timestamp_manifest"]
    expected_frames = len(json.loads(manifest_path.read_text())["frames"])

    result = subprocess.run(
        [str(args.work_dir / "lidar_app"), "--async", "--queue", "1",
         "--config", str(args.config)],
        cwd=args.work_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=args.timeout)
    if result.returncode:
        print(result.stdout[-4000:], file=sys.stderr)
        raise RuntimeError("online navigation pipeline failed")

    rows = [json.loads(line) for line in output_path.read_text().splitlines() if line.strip()]
    assert len(rows) == expected_frames, (
        f"expected {expected_frames} control records, got {len(rows)}")
    frames = [row["frame"] for row in rows]
    assert frames == sorted(set(frames)), "control frames are not strictly increasing"

    tracking = 0
    emergency = 0
    for row in rows:
        for key in ("throttle", "brake", "steering", "current_speed_mps",
                    "target_speed_mps"):
            assert finite_number(row[key]), f"frame {row['frame']} has non-finite {key}"
        assert 0.0 <= row["throttle"] <= 1.0
        assert 0.0 <= row["brake"] <= 1.0
        assert -1.0 <= row["steering"] <= 1.0
        if not row["valid"]:
            assert row["emergency"], "invalid control command must request emergency stop"
        if row["emergency"] or not row["valid"]:
            emergency += row["emergency"]
            assert row["brake"] == 1.0 and row["throttle"] == 0.0
            assert row["steering"] == 0.0
        else:
            assert not row["emergency"]
        tracking += row["status"] in ("Tracking", "Braking", "Hold")
        if row["total_latency_ms"] >= 0:
            assert row["total_latency_ms"] + 1e-3 >= row["plan_latency_ms"] >= -1

    assert tracking > 0, "pipeline never produced a valid tracking command"
    assert emergency > 0, "expected authoritative fail-safe commands on degraded frames"

    summary = json.loads(summary_path.read_text())
    assert summary["commands"] == len(rows)
    assert summary["emergency_commands"] == emergency
    assert summary["plan_latency"]["samples"] > 0
    assert summary["total_latency"]["samples"] == len(rows)
    print(f"online navigation passed: frames={len(rows)} tracking={tracking} "
          f"emergency={emergency} "
          f"total_ms_mean={summary['total_latency']['mean_ms']:.2f}")


if __name__ == "__main__":
    main()
