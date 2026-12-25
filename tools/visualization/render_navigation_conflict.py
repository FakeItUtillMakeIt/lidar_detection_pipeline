#!/usr/bin/env python3
"""Inspect a navigation replay step in the recorded sensor coordinate system."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


BG = (26, 22, 19)
TEXT = (242, 242, 240)
MUTED = (181, 168, 154)
CYAN = (238, 215, 81)
AMBER = (62, 185, 255)
RED = (78, 80, 244)
PURPLE = (249, 154, 195)


def label(image, xy, text, color=TEXT, size=.5):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def sensor_xy(points, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return (np.asarray(points) - (x, y)) @ np.array([[c, -s], [s, c]])


def panel(frame, center, span, path, ego, vehicle, actor_id):
    side = 540
    scale = side / span
    # Sensor forward points up, left points left. Input grid is x-major.
    def pixel(xy):
        return np.rint(side / 2 - (np.asarray(xy) - center)[..., ::-1] * scale).astype(np.int32)

    grid = np.asarray(frame["cost"]).reshape(frame["width"], frame["height"])
    colors = np.full((*grid.shape, 3), (49, 43, 38), np.uint8)
    colors[grid > 0] = (71, 71, 115)
    colors[grid >= frame["threshold"]] = RED
    res = frame["resolution"]
    start = pixel(np.array(frame["origin"]) + res / 2)
    transform = np.array([[-scale * res, 0, start[0]], [0, -scale * res, start[1]]])
    image = cv2.warpAffine(colors, transform, (side, side), flags=cv2.INTER_NEAREST,
                           borderValue=BG)
    cv2.polylines(image, [pixel(path)], False, CYAN, 2, cv2.LINE_AA)

    def box(x, y, yaw, length, width, color, thickness=1):
        c, s = math.cos(yaw), math.sin(yaw)
        corners = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * (length / 2, width / 2)
        points = corners @ np.array([[c, s], [-s, c]]) + (x, y)
        cv2.polylines(image, [pixel(points)], True, color, thickness, cv2.LINE_AA)

    for item in frame["stationary"]:
        box(*item, PURPLE)
    for actor in frame["moving"]:
        selected = actor_id >= 0 and actor["id"] == actor_id
        color = (255, 195, 246) if selected else PURPLE
        samples = np.asarray(actor["samples"])
        cv2.polylines(image, [pixel(samples[:, :2])], False, color, 2 if selected else 1, cv2.LINE_AA)
        box(*samples[0, :3], actor["w"], actor["l"], color)
        if selected:
            for x, y, yaw, margin in samples[1::2]:
                box(x, y, yaw, actor["w"] + 2 * margin, actor["l"] + 2 * margin, color)
            label(image, pixel(samples[0, :2]) + (5, -6), f'#{actor_id}', color)
    box(0, 0, 0, 4.5, 1.9, TEXT, 2)
    box(*ego, vehicle["length_m"], vehicle["width_m"], AMBER, 2)
    cv2.circle(image, pixel(ego[:2]), 3, AMBER, -1, cv2.LINE_AA)
    return image


def render(folder, step, recording=None):
    summary = json.loads((folder / "summary.json").read_text())
    with (folder / "trajectory.csv").open() as stream:
        row = next((r for r in csv.DictReader(stream) if int(r["step"]) == step), None)
    if not row or int(row["perception_frame"]) < 0:
        raise ValueError("Step has no associated perception frame")
    with Path(recording or summary["perception"]).open() as stream:
        for line in stream:
            frame = json.loads(line)
            if frame["frame"] != summary["frame"]:
                raise ValueError("Perception map frame mismatch")
            if frame["id"] == int(row["perception_frame"]):
                break
        else:
            raise ValueError("Missing perception frame")
    with (folder / "route.csv").open() as stream:
        route = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(stream)]
    pose = frame["pose"]
    path = sensor_xy(route, pose)
    xy = sensor_xy([float(row["x"]), float(row["y"])], pose)
    ego = (*xy, float(row["yaw_rad"]) - pose[2])
    image = np.full((750, 1152, 3), BG, np.uint8)
    actor_id = int(row["conflict_object"])
    action = row["action"] or summary["closed_loop"]["status"]
    label(image, (24, 33), f'{summary["frame"]}    /    STEP {step}    /    FRAME {frame["id"]}', CYAN, .62)
    label(image, (24, 65), f'{action.upper()}    {float(row["time_s"]):.1f} s    '
          f'{float(row["speed_mps"]):.2f} m/s    History {row["history_used"]}', AMBER, .55)
    if actor_id >= 0:
        label(image, (790, 65), f'Track #{actor_id}    conflict +{float(row["conflict_s"]):.2f} s', PURPLE)
    for x, title, center, span in [(24, "SENSOR VIEW", np.zeros(2), 86),
                                    (588, "SIMULATED VEHICLE", xy, 24)]:
        label(image, (x, 102), f'{title}   /   {span} m', MUTED)
        image[118:658, x:x+540] = panel(frame, center, span, path, ego, summary["vehicle"], actor_id)
    for x, color, name in [(24, TEXT, "Sensor origin"), (225, AMBER, "Simulation"),
                            (410, CYAN, "Route"), (545, RED, "Lethal cell"),
                            (715, PURPLE, "Objects and forecasts")]:
        cv2.rectangle(image, (x, 682), (x+12, 694), color, -1)
        label(image, (x+21, 694), name)
    label(image, (24, 729), "Forward is up. Dark background is outside the current grid. Forecasts start at observation time.", MUTED)
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--perception", type=Path)
    args = parser.parse_args()
    output = args.folder / f"conflict-{args.step:04d}.png"
    if not cv2.imwrite(str(output), render(args.folder, args.step, args.perception)):
        raise OSError(output)
    print(output)
