#!/usr/bin/env python3
"""Render an offline global navigation replay from SQLite, route and trajectory."""
import argparse
import base64
import bisect
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np

SHAPE = (32, 32, 16)
PRIORITY = np.array([0] * 9 + [1, 1, 2, 1, 5, 4, 3, 4, 2, 5, 5], np.uint8)


def rgb(r, g, b):
    return (b, g, r)


BG = rgb(17, 21, 19)
PANEL = rgb(25, 31, 27)
PANEL_ALT = rgb(31, 38, 33)
BORDER = rgb(53, 65, 57)
TEXT = rgb(237, 241, 234)
MUTED = rgb(151, 164, 155)
FAINT = rgb(41, 50, 44)
CYAN = rgb(86, 198, 207)
AMBER = rgb(242, 168, 72)
GREEN = rgb(108, 196, 134)
RED = rgb(225, 105, 101)
INK = rgb(12, 16, 14)

PALETTE = np.asarray([
    rgb(24, 29, 27), rgb(107, 93, 86), rgb(105, 113, 93), rgb(102, 92, 81),
    rgb(112, 102, 81), rgb(105, 96, 73), rgb(152, 109, 89), rgb(101, 103, 125),
    rgb(125, 96, 113), rgb(76, 98, 108), rgb(68, 85, 93), rgb(106, 90, 73),
    rgb(65, 77, 65), rgb(101, 89, 94), rgb(117, 92, 77), rgb(52, 94, 69),
    rgb(95, 78, 63), rgb(70, 85, 67), rgb(119, 110, 90), rgb(157, 142, 92),
], np.uint8)
LEGEND = (
    ("Road", PALETTE[9]),
    ("Corridor", rgb(38, 64, 72)),
    ("Sidewalk", PALETTE[11]),
    ("Building", PALETTE[13]),
    ("Vegetation", PALETTE[15]),
    ("Terrain", PALETTE[17]),
)


@dataclass
class RoutePoint:
    x: float
    y: float
    z: float
    clearance: float
    heading: float
    arc: float


@dataclass
class TrajectoryPoint:
    time: float
    x: float
    y: float
    yaw: float
    speed: float
    steering: float
    throttle: float
    brake: float
    route_s: float
    cross_track: float
    remaining: float
    segment: int


@dataclass
class MapRaster:
    frame: str
    version: float
    resolution: float
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    scale: float
    image: np.ndarray
    road_cells: int

    @property
    def width_m(self):
        return self.max_x - self.min_x

    @property
    def height_m(self):
        return self.max_y - self.min_y


@dataclass
class State:
    time: float
    x: float
    y: float
    yaw: float
    speed: float
    steering: float
    throttle: float
    brake: float
    route_s: float
    cross_track: float
    remaining: float
    segment: int


def finite(value, name):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"Non-finite {name}")
    return value


def load_route(path):
    points = []
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"index", "x", "y", "z", "clearance_m", "heading_rad", "arc_length_m"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} is missing route columns")
        for row in reader:
            points.append(RoutePoint(
                finite(row["x"], "route x"), finite(row["y"], "route y"),
                finite(row["z"], "route z"), finite(row["clearance_m"], "route clearance"),
                finite(row["heading_rad"], "route heading"),
                finite(row["arc_length_m"], "route arc length")))
    if len(points) < 2:
        raise ValueError("Route needs at least two points")
    if abs(points[0].arc) > 1e-6 or points[-1].arc <= 0:
        raise ValueError("Route arc length must start at zero and increase")
    if any(b.arc < a.arc for a, b in zip(points, points[1:])):
        raise ValueError("Route arc lengths must be monotonic")
    return points


def load_trajectory(path, route):
    points = []
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "step", "time_s", "x", "y", "yaw_rad", "speed_mps", "steering_rad",
            "throttle", "brake", "route_s", "cross_track_m", "remaining_m",
            "route_segment",
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} is missing trajectory columns")
        for row in reader:
            segment = int(row["route_segment"])
            if segment < 0 or segment >= len(route) - 1:
                raise ValueError("Trajectory route segment is outside the route")
            points.append(TrajectoryPoint(
                finite(row["time_s"], "time"), finite(row["x"], "trajectory x"),
                finite(row["y"], "trajectory y"), finite(row["yaw_rad"], "yaw"),
                finite(row["speed_mps"], "speed"), finite(row["steering_rad"], "steering"),
                finite(row["throttle"], "throttle"), finite(row["brake"], "brake"),
                finite(row["route_s"], "route progress"),
                finite(row["cross_track_m"], "cross-track"),
                finite(row["remaining_m"], "remaining distance"), segment))
    if not points:
        raise ValueError("Trajectory is empty")
    if any(b.time <= a.time for a, b in zip(points, points[1:])):
        raise ValueError("Trajectory times must be strictly increasing")
    return points


def load_summary(path, map_frame, resolution):
    if path is None:
        return {}
    with Path(path).open() as stream:
        summary = json.load(stream)
    frame = summary.get("frame")
    if frame not in (None, "") and frame != map_frame:
        raise ValueError("Summary map frame does not match the database")
    route = summary.get("route", {})
    if "resolution_m" in route and not np.isclose(route["resolution_m"], resolution):
        raise ValueError("Summary route resolution does not match the database")
    return summary


def read_tiles(db):
    return db.execute("SELECT x,y,z,labels FROM tiles ORDER BY x,y,z")


def rasterize_map(database, route, max_map_width, scale_limit):
    path = Path(database).resolve()
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        row = db.execute("SELECT version,frame,res FROM metadata WHERE id=1").fetchone()
        if row is None or row[0] != 1 or not np.isfinite(row[2]) or row[2] <= 0:
            raise ValueError("Unsupported global map metadata")
        resolution = float(row[2])
        frame = str(row[1])

        min_gx = min_gy = 1 << 60
        max_gx = max_gy = -(1 << 60)
        road_cells = 0
        for tile_x, tile_y, _tile_z, blob in read_tiles(db):
            labels = np.frombuffer(blob, np.uint8).reshape(SHAPE)
            present = (labels != 0).any(axis=2)
            ij = np.argwhere(present)
            if not len(ij):
                continue
            min_gx = min(min_gx, int(tile_x) * 32 + int(ij[:, 0].min()))
            max_gx = max(max_gx, int(tile_x) * 32 + int(ij[:, 0].max()))
            min_gy = min(min_gy, int(tile_y) * 32 + int(ij[:, 1].min()))
            max_gy = max(max_gy, int(tile_y) * 32 + int(ij[:, 1].max()))
            road_cells += int((labels == 9).any(axis=2).sum())
        if road_cells == 0 or min_gx > max_gx:
            raise ValueError("Global map has no static semantic cells")

        pad_m = 10.0
        pad_cells = int(np.ceil(pad_m / resolution))
        route_min_x = min(p.x for p in route)
        route_max_x = max(p.x for p in route)
        route_min_y = min(p.y for p in route)
        route_max_y = max(p.y for p in route)
        min_gx = min(min_gx, int(np.floor(route_min_x / resolution)))
        max_gx = max(max_gx, int(np.floor(route_max_x / resolution)))
        min_gy = min(min_gy, int(np.floor(route_min_y / resolution)))
        max_gy = max(max_gy, int(np.floor(route_max_y / resolution)))
        cell_x0 = min_gx - pad_cells
        cell_y0 = min_gy - pad_cells
        cell_x1 = max_gx + pad_cells + 1
        cell_y1 = max_gy + pad_cells + 1
        grid_w = cell_x1 - cell_x0
        grid_h = cell_y1 - cell_y0
        if grid_w <= 0 or grid_h <= 0 or grid_w * grid_h > 25_000_000:
            raise ValueError("Global map routing bounds are too large for visualization")
        cells = np.zeros((grid_h, grid_w), np.uint8)
        for tile_x, tile_y, _tile_z, blob in read_tiles(db):
            labels = np.frombuffer(blob, np.uint8).reshape(SHAPE)
            score = PRIORITY[labels].astype(np.uint16) * 32 + labels
            best_z = score.argmax(axis=2)
            best_priority = np.take_along_axis(score, best_z[..., None], axis=2)[..., 0] >> 5
            best_label = np.take_along_axis(labels, best_z[..., None], axis=2)[..., 0]
            gxs = int(tile_x) * 32 + np.arange(32)
            gys = int(tile_y) * 32 + np.arange(32)
            ix = gxs - cell_x0
            iy = gys - cell_y0
            valid_x = (ix >= 0) & (ix < grid_w)
            valid_y = (iy >= 0) & (iy < grid_h)
            if not valid_x.any() or not valid_y.any():
                continue
            xv = np.where(valid_x)[0]
            yv = np.where(valid_y)[0]
            # SQLite tiles are [x,y,z], while image matrices are [row,column].
            sub_priority = best_priority[np.ix_(xv, yv)].T
            sub_label = best_label[np.ix_(xv, yv)].T
            dest_y, dest_x = iy[yv], ix[xv]
            dst = cells[np.ix_(dest_y, dest_x)]
            dst_priority = PRIORITY[dst]
            update = (sub_priority > 0) & (sub_priority >= dst_priority)
            dst[update] = sub_label[update]
            cells[np.ix_(dest_y, dest_x)] = dst

    min_x = cell_x0 * resolution
    min_y = cell_y0 * resolution
    max_x = cell_x1 * resolution
    max_y = cell_y1 * resolution
    width_m = max_x - min_x
    height_m = max_y - min_y
    scale = min(scale_limit, max_map_width / max(width_m, height_m))
    scale = max(scale, 1.0)
    width_px = max(2, int(round(width_m * scale)))
    height_px = max(2, int(round(height_m * scale)))
    cell_image = PALETTE[cells[::-1]]
    image = cv2.resize(cell_image, (width_px, height_px), interpolation=cv2.INTER_NEAREST)
    return MapRaster(frame, 1.0, resolution, min_x, min_y, max_x, max_y,
                     scale, image, road_cells)


def interpolate_state(points, value, by_time=True):
    if len(points) == 1:
        p = points[0]
        return State(p.time, p.x, p.y, p.yaw, p.speed, p.steering, p.throttle,
                     p.brake, p.route_s, p.cross_track, p.remaining, p.segment)
    keys = [p.time for p in points] if by_time else list(range(len(points)))
    idx = int(np.searchsorted(keys, value, side="right") - 1)
    idx = max(0, min(idx, len(points) - 2))
    a, b = points[idx], points[idx + 1]
    ka, kb = keys[idx], keys[idx + 1]
    t = float(np.clip((value - ka) / (kb - ka), 0.0, 1.0))

    def lerp(x, y):
        return x + (y - x) * t

    return State(
        lerp(a.time, b.time), lerp(a.x, b.x), lerp(a.y, b.y),
        a.yaw + np.arctan2(np.sin(b.yaw - a.yaw), np.cos(b.yaw - a.yaw)) * t,
        max(0.0, lerp(a.speed, b.speed)), lerp(a.steering, b.steering),
        np.clip(lerp(a.throttle, b.throttle), 0.0, 1.0),
        np.clip(lerp(a.brake, b.brake), 0.0, 1.0),
        lerp(a.route_s, b.route_s), lerp(a.cross_track, b.cross_track),
        max(0.0, lerp(a.remaining, b.remaining)), a.segment)


def point_at_route(route, s):
    arcs = [p.arc for p in route]
    i = int(np.searchsorted(arcs, s, side="right") - 1)
    i = max(0, min(i, len(route) - 2))
    a, b = route[i], route[i + 1]
    t = float(np.clip((s - a.arc) / max(b.arc - a.arc, 1e-9), 0.0, 1.0))
    return a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t


class Transform:
    def __init__(self, raster, origin_x, origin_y, ppm):
        self.raster = raster
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.ppm = ppm

    def point(self, x, y):
        return (self.origin_x + (x - self.raster.min_x) * self.ppm,
                self.origin_y + (self.raster.max_y - y) * self.ppm)

    def points(self, xs, ys):
        return np.column_stack((
            self.origin_x + (np.asarray(xs) - self.raster.min_x) * self.ppm,
            self.origin_y + (self.raster.max_y - np.asarray(ys)) * self.ppm,
        )).round().astype(np.int32)


def paste_image(view, image, x, y):
    h, w = image.shape[:2]
    vh, vw = view.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(vw, x + w), min(vh, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    view[y0:y1, x0:x1] = image[y0 - y:y1 - y, x0 - x:x1 - x]


def draw_text(image, text, x, y, size=0.55, color=TEXT, thickness=1, align="left"):
    scale = size
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
    if align == "right":
        x -= width
    elif align == "center":
        x -= width * 0.5
    cv2.putText(image, text, (int(round(x)), int(round(y))),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_grid(view, transform, spacing=25.0, color=None):
    color = FAINT if color is None else color
    h, w = view.shape[:2]
    ppm = transform.ppm
    wx0 = transform.raster.min_x - transform.origin_x / ppm
    wx1 = wx0 + w / ppm
    wy1 = transform.raster.max_y + transform.origin_y / ppm
    wy0 = wy1 - h / ppm
    for x in np.arange(np.floor(wx0 / spacing) * spacing, wx1 + spacing, spacing):
        px = int(round(transform.origin_x + (x - transform.raster.min_x) * ppm))
        cv2.line(view, (px, 0), (px, h - 1), color, 1, cv2.LINE_AA)
    for y in np.arange(np.floor(wy0 / spacing) * spacing, wy1 + spacing, spacing):
        py = int(round(transform.origin_y + (transform.raster.max_y - y) * ppm))
        cv2.line(view, (0, py), (w - 1, py), color, 1, cv2.LINE_AA)


def draw_scale_bar(view, transform):
    target = (view.shape[1] * 0.16) / max(transform.ppm, 1e-6)
    power = 10 ** np.floor(np.log10(max(target, 1e-6)))
    meters = max(v for v in (power, 2 * power, 5 * power) if v <= target) if target >= 1 else 1
    pixels = max(20, int(round(meters * transform.ppm)))
    x1 = view.shape[1] - 18
    x0 = x1 - pixels
    y = view.shape[0] - 20
    cv2.rectangle(view, (x0 - 7, y - 22), (x1 + 7, y + 8), INK, -1)
    cv2.line(view, (x0, y), (x1, y), TEXT, 2, cv2.LINE_AA)
    draw_text(view, f"{meters:g} m", x0, y - 7, 0.43, TEXT)


def draw_map_legend(view):
    width = 398
    height = 30
    overlay = view.copy()
    cv2.rectangle(overlay, (10, 10), (10 + width, 10 + height), INK, -1)
    cv2.addWeighted(overlay, 0.82, view, 0.18, 0.0, view)
    x = 20
    for label, color in LEGEND:
        cv2.rectangle(view, (x, 20), (x + 10, 30),
                      tuple(int(channel) for channel in color), -1)
        draw_text(view, label, x + 15, 30, 0.32, TEXT)
        x += 15 + cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)[0][0] + 9


def route_pixel_path(route, transform):
    return transform.points([p.x for p in route], [p.y for p in route])


def draw_polyline(view, points, color, thickness, dashed=False):
    if len(points) < 2:
        return
    if not dashed:
        cv2.polylines(view, [points], False, color, thickness, cv2.LINE_AA)
        return
    for i in range(0, len(points) - 1, 2):
        cv2.line(view, tuple(points[i]), tuple(points[i + 1]), color, thickness, cv2.LINE_AA)


def draw_navigation_layers(view, transform, raster, route, trajectory, state, time):
    draw_grid(view, transform)
    corridor = view.copy()
    for a, b in zip(route, route[1:]):
        pa = transform.point(a.x, a.y)
        pb = transform.point(b.x, b.y)
        width = max(2, int(round(2.0 * min(a.clearance, b.clearance) * transform.ppm)))
        cv2.line(corridor, tuple(np.round(pa).astype(int)),
                 tuple(np.round(pb).astype(int)), rgb(38, 64, 72),
                 width, cv2.LINE_AA)
    cv2.addWeighted(corridor, 0.58, view, 0.42, 0.0, view)
    planned = route_pixel_path(route, transform)
    draw_polyline(view, planned, rgb(81, 112, 116), 2, dashed=True)

    start = transform.point(route[0].x, route[0].y)
    goal = transform.point(route[-1].x, route[-1].y)
    cv2.circle(view, tuple(np.round(start).astype(int)), 7, INK, -1, cv2.LINE_AA)
    cv2.circle(view, tuple(np.round(start).astype(int)), 4, GREEN, -1, cv2.LINE_AA)
    cv2.circle(view, tuple(np.round(goal).astype(int)), 9, INK, -1, cv2.LINE_AA)
    cv2.circle(view, tuple(np.round(goal).astype(int)), 6, AMBER, 2, cv2.LINE_AA)

    actual = [(p.x, p.y) for p in trajectory if p.time <= state.time + 1e-9]
    actual.append((state.x, state.y))
    if len(actual) >= 2:
        pts = transform.points([p[0] for p in actual], [p[1] for p in actual])
        draw_polyline(view, pts, INK, 6)
        draw_polyline(view, pts, AMBER, 3)

    arcs = [p.arc for p in route]
    first = int(np.searchsorted(arcs, state.route_s, side="right") - 1)
    first = max(0, min(first, len(route) - 1))
    future = [transform.point(*point_at_route(route, state.route_s))]
    for p in route[first:]:
        if p.arc + 1e-6 >= state.route_s:
            future.append(transform.point(p.x, p.y))
    if len(future) >= 2:
        pts = np.round(np.asarray(future)).astype(np.int32)
        draw_polyline(view, pts, INK, 7)
        draw_polyline(view, pts, CYAN, 4)

    vehicle = [(state.x, state.y)]
    cv2.circle(view, tuple(np.round(transform.point(state.x, state.y)).astype(int)),
               10, INK, -1, cv2.LINE_AA)
    cv2.circle(view, tuple(np.round(transform.point(state.x, state.y)).astype(int)),
               7, CYAN, -1, cv2.LINE_AA)
    draw_scale_bar(view, transform)


def draw_vehicle(view, transform, state, length, width):
    c, s = np.cos(state.yaw), np.sin(state.yaw)
    local = np.array([
        [length * 0.5, width * 0.5],
        [length * 0.5, -width * 0.5],
        [-length * 0.5, -width * 0.5],
        [-length * 0.5, width * 0.5],
    ])
    world = local @ np.array([[c, s], [-s, c]]) + np.array([state.x, state.y])
    pts = transform.points(world[:, 0], world[:, 1])
    cv2.fillConvexPoly(view, pts, rgb(236, 240, 231), cv2.LINE_AA)
    cv2.polylines(view, [pts], True, INK, 2, cv2.LINE_AA)
    front = transform.point(state.x + c * length * 0.58, state.y + s * length * 0.58)
    center = transform.point(state.x, state.y)
    cv2.arrowedLine(view, tuple(np.round(center).astype(int)),
                    tuple(np.round(front).astype(int)), CYAN, 2, cv2.LINE_AA, tipLength=0.35)


def fit_transform(raster, width, height):
    span_x, span_y = raster.width_m, raster.height_m
    ppm = min(width / span_x, height / span_y) * 0.96
    ox = (width - span_x * ppm) * 0.5
    oy = (height - span_y * ppm) * 0.5
    return Transform(raster, ox, oy, ppm)


def follow_transform(raster, state, width, height, follow_width):
    ppm = width / follow_width
    ox = width * 0.5 - (state.x - raster.min_x) * ppm
    oy = height * 0.5 - (raster.max_y - state.y) * ppm
    return Transform(raster, ox, oy, ppm)


def draw_follow_map(view, raster, transform, state):
    h, w = view.shape[:2]
    view_w_m = w / transform.ppm
    view_h_m = h / transform.ppm
    source_scale = transform.ppm / raster.scale
    sx = (state.x - raster.min_x) * raster.scale
    sy = (raster.max_y - state.y) * raster.scale
    src_x0 = max(0, int(np.floor(sx - view_w_m * raster.scale * 0.5)))
    src_y0 = max(0, int(np.floor(sy - view_h_m * raster.scale * 0.5)))
    src_x1 = min(raster.image.shape[1], int(np.ceil(sx + view_w_m * raster.scale * 0.5)))
    src_y1 = min(raster.image.shape[0], int(np.ceil(sy + view_h_m * raster.scale * 0.5)))
    if src_x1 <= src_x0 or src_y1 <= src_y0:
        view[:] = PANEL
        return
    crop = raster.image[src_y0:src_y1, src_x0:src_x1]
    dw = max(1, int(round((src_x1 - src_x0) * source_scale)))
    dh = max(1, int(round((src_y1 - src_y0) * source_scale)))
    resized = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_AREA if source_scale < 1 else cv2.INTER_LINEAR)
    dest_x = int(round(w * 0.5 - (sx - src_x0) * source_scale))
    dest_y = int(round(h * 0.5 - (sy - src_y0) * source_scale))
    paste_image(view, resized, dest_x, dest_y)


def panel_background(image, x, y, w, h):
    cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), PANEL, -1)
    cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), BORDER, 1, cv2.LINE_AA)


def load_world_traffic(summary):
    """Recorded boxes at their measurement times in the navigation frame."""
    if not summary.get("world_replay"):
        return []
    traffic = []
    with Path(summary["perception"]).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["frame"] != summary["frame"]:
                raise ValueError("Traffic map frame mismatch")
            if not traffic:
                start = row["time_ns"]
            time = (row["time_ns"] - start) * 1e-9
            if traffic and time <= traffic[-1][0]:
                raise ValueError("Traffic timestamps must increase")
            x, y, yaw = row["pose"]
            c, s = np.cos(yaw), np.sin(yaw)
            boxes = []
            for u, v, angle, length, width in row["stationary"] + [
                    [*a["samples"][0][:3], a["w"], a["l"]] for a in row["moving"]]:
                center = np.array([x + c * u - s * v, y + s * u + c * v])
                ca, sa = np.cos(yaw + angle), np.sin(yaw + angle)
                offsets = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * (length / 2, width / 2)
                corners = offsets @ np.array([[ca, sa], [-sa, ca]]) + center
                boxes.append(corners.round(4).tolist())
            traffic.append([time, boxes])
    if not traffic or abs(traffic[-1][0] - summary["recording_duration_s"]) > 1e-5:
        raise ValueError("Traffic duration does not match world replay")
    return traffic


def draw_traffic(view, transform, boxes):
    for box in boxes:
        points = np.asarray(box)
        pixels = transform.points(points[:, 0], points[:, 1])
        cv2.polylines(view, [pixels], True, INK, 4, cv2.LINE_AA)
        cv2.polylines(view, [pixels], True, rgb(212, 152, 251), 2, cv2.LINE_AA)


class VideoRenderer:
    def __init__(self, raster, route, trajectory, summary, follow_width=64.0):
        self.raster = raster
        self.route = route
        self.trajectory = trajectory
        self.summary = summary
        self.traffic = load_world_traffic(summary)
        self.times = [t for t, _ in self.traffic]
        self.width, self.height = 1440, 900
        self.overview_rect = (24, 84, 840, 792)
        self.overview_content = (40, 132, 808, 728)
        self.follow_rect = (880, 84, 536, 792)
        self.follow_content = (896, 132, 504, 420)
        self.hud_rect = (896, 572, 504, 288)
        self.follow_width = follow_width
        self.overview_transform = fit_transform(raster, 808, 728)
        self.overview_base = np.full((728, 808, 3), PANEL, np.uint8)
        span_x = raster.width_m * self.overview_transform.ppm
        span_y = raster.height_m * self.overview_transform.ppm
        dw, dh = max(1, int(round(span_x))), max(1, int(round(span_y)))
        resized = cv2.resize(raster.image, (dw, dh), interpolation=cv2.INTER_AREA)
        paste_image(self.overview_base, resized,
                    int(round(self.overview_transform.origin_x)),
                    int(round(self.overview_transform.origin_y)))
        vehicle = summary.get("vehicle", {})
        self.vehicle_length = float(vehicle.get("length_m", 4.5))
        self.vehicle_width = float(vehicle.get("width_m", 1.9))
        loop = summary.get("closed_loop", {})
        self.simulation_ok = loop.get("reached", True) and not loop.get("collision", False)
        self.duration = trajectory[-1].time
        route_summary = summary.get("route", {})
        self.route_length = float(route_summary.get("length_m", route[-1].arc))
        self.max_cross = float(loop.get("max_cross_track_m", 0.0))
        self.goal_error = float(loop.get("goal_error_m", 0.0))

    def render(self, state):
        frame = np.full((self.height, self.width, 3), BG, np.uint8)
        self.draw_header(frame, state)
        panel_background(frame, *self.overview_rect)
        panel_background(frame, *self.follow_rect)
        x, y, w, h = self.overview_rect
        draw_text(frame, "ROUTE OVERVIEW", x + 18, y + 31, 0.58, TEXT, 1)
        draw_text(frame, f"fit  {self.overview_transform.ppm:.2f} px/m", x + w - 18,
                  y + 31, 0.45, MUTED, 1, "right")
        x, y, w, h = self.follow_rect
        draw_text(frame, "VEHICLE FOLLOW", x + 18, y + 31, 0.58, TEXT, 1)
        draw_text(frame, f"{self.follow_width:g} m window", x + w - 18,
                  y + 31, 0.45, MUTED, 1, "right")

        overview = self.overview_base.copy()
        draw_navigation_layers(overview, self.overview_transform, self.raster, self.route,
                               self.trajectory, state, state.time)
        boxes = self.traffic[bisect.bisect_right(self.times, state.time) - 1][1] if self.traffic else []
        draw_traffic(overview, self.overview_transform, boxes)
        draw_map_legend(overview)
        draw_vehicle(overview, self.overview_transform, state,
                     self.vehicle_length, self.vehicle_width)
        ox, oy, ow, oh = self.overview_content
        frame[oy:oy + oh, ox:ox + ow] = overview

        fx, fy, fw, fh = self.follow_content
        follow = np.full((fh, fw, 3), PANEL, np.uint8)
        transform = follow_transform(self.raster, state, fw, fh, self.follow_width)
        draw_follow_map(follow, self.raster, transform, state)
        draw_navigation_layers(follow, transform, self.raster, self.route,
                               self.trajectory, state, state.time)
        draw_traffic(follow, transform, boxes)
        draw_map_legend(follow)
        draw_vehicle(follow, transform, state, self.vehicle_length, self.vehicle_width)
        frame[fy:fy + fh, fx:fx + fw] = follow

        self.draw_hud(frame, state)
        return frame

    def draw_header(self, frame, state):
        cv2.rectangle(frame, (0, 0), (self.width - 1, 71), PANEL_ALT, -1)
        cv2.line(frame, (0, 71), (self.width - 1, 71), BORDER, 1, cv2.LINE_AA)
        draw_text(frame, "GLOBAL MAP NAVIGATION REPLAY", 28, 32, 0.72, TEXT, 2)
        subtitle = (
            f"{self.raster.frame}  |  {self.route_length:.1f} m planned  |  "
            f"{self.duration:.1f} s closed-loop  |  static class-9 road map"
        )
        if self.traffic:
            subtitle = f"{self.raster.frame}  |  {self.route_length:.1f} m  |  Offline world replay"
            frozen = state.time > self.times[-1]
            message = "FROZEN FINAL FRAME" if frozen else "RECORDED OBJECTS"
            draw_text(frame, message, 930, 43, .56, AMBER if frozen else rgb(212, 152, 251), 2)
        draw_text(frame, subtitle, 29, 57, 0.46, MUTED)
        status = "REACHED" if self.simulation_ok and state.time >= self.duration - 0.06 else (
            "DRIVING" if self.simulation_ok else "SIMULATION FAILED")
        color = GREEN if status == "REACHED" else CYAN if status == "DRIVING" else RED
        badge_w = 142
        cv2.rectangle(frame, (self.width - 170, 20), (self.width - 28, 52), PANEL, -1)
        cv2.rectangle(frame, (self.width - 170, 20), (self.width - 28, 52), color, 1, cv2.LINE_AA)
        draw_text(frame, status, self.width - 99, 41, 0.49, color, 2, "center")

    def draw_hud(self, frame, state):
        x, y, w, h = self.hud_rect
        panel_background(frame, x, y, w, h)
        cv2.line(frame, (x + 16, y + 42), (x + w - 16, y + 42), BORDER, 1, cv2.LINE_AA)
        draw_text(frame, "TELEMETRY", x + 18, y + 29, 0.55, TEXT, 1)
        draw_text(frame, f"{state.time:05.1f} / {self.duration:05.1f} s",
                  x + w - 18, y + 29, 0.48, MUTED, 1, "right")

        col1, col2, col3 = x + 18, x + 190, x + 350
        row1, row2 = y + 72, y + 112

        def metric(label, value, px, py):
            draw_text(frame, label.upper(), px, py, 0.39, MUTED)
            draw_text(frame, value, px, py + 25, 0.64, TEXT, 2)

        metric("speed", f"{state.speed * 3.6:5.1f} km/h", col1, row1)
        metric("cross-track", f"{abs(state.cross_track):4.2f} m", col2, row1)
        metric("remaining", f"{max(0.0, state.remaining):5.1f} m", col3, row1)
        metric("steering", f"{np.degrees(state.steering):+5.1f} deg", col1, row2)
        metric("max cross-track", f"{self.max_cross:4.2f} m", col2, row2)
        metric("goal error", f"{self.goal_error:4.2f} m", col3, row2)

        progress = float(np.clip(state.route_s / max(self.route_length, 1e-9), 0.0, 1.0))
        bar_x, bar_w = x + 116, w - 134
        bar_y = y + 166
        draw_text(frame, "ROUTE", x + 18, bar_y + 12, 0.38, MUTED)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 8), PANEL_ALT, -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + 8),
                      CYAN, -1)
        draw_text(frame, f"{state.route_s:.1f} / {self.route_length:.1f} m",
                  x + w - 18, bar_y + 27, 0.38, MUTED, 1, "right")
        self.draw_control_bar(frame, "THROTTLE", state.throttle, x, y, w, 210, GREEN)
        self.draw_control_bar(frame, "BRAKE", state.brake, x, y, w, 238, AMBER)

    @staticmethod
    def draw_control_bar(frame, label, value, x, y, width, offset, color):
        bar_x, bar_w = x + 116, width - 150
        bar_y = y + offset - 14
        draw_text(frame, label, x + 18, bar_y + 10, 0.34, MUTED)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 5), PANEL_ALT, -1)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + int(bar_w * np.clip(value, 0.0, 1.0)), bar_y + 5),
                      color, -1)
        draw_text(frame, f"{value:4.2f}", x + width - 18, bar_y + 7, 0.32, MUTED, 1, "right")


def write_video(renderer, trajectory, path, fps, total_frames=None):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps,
                             (renderer.width, renderer.height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open the MP4 encoder")
    duration = trajectory[-1].time - trajectory[0].time
    count = total_frames or max(1, int(round(duration * fps)) + 1)
    written = 0
    try:
        for i in range(count):
            time = trajectory[0].time + duration * i / max(count - 1, 1)
            state = interpolate_state(trajectory, time)
            writer.write(renderer.render(state))
            written += 1
    finally:
        writer.release()
    return written


def encode_map_jpeg(raster):
    ok, data = cv2.imencode(".jpg", raster.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Could not encode map background")
    return base64.b64encode(data.tobytes()).decode("ascii")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Offline Navigation Replay</title>
<style>
:root{--bg:#111513;--panel:#19201c;--panel2:#202922;--line:#354239;--ink:#edf2eb;
--muted:#98a99c;--faint:#46574b;--cyan:#56c6cf;--amber:#f2a848;--green:#6cc486;--red:#e16965}
*{box-sizing:border-box}html,body{margin:0;min-height:100%;background:var(--bg);color:var(--ink);
font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
body{display:flex;flex-direction:column;min-height:100vh}
.masthead{display:flex;align-items:center;justify-content:space-between;gap:18px;padding:14px 20px;
background:var(--panel2);border-bottom:1px solid var(--line)}
.title{font-size:16px;font-weight:700;letter-spacing:.03em}.subtitle{font-size:11px;color:var(--muted);margin-top:4px}
.badge{border:1px solid var(--green);color:var(--green);padding:6px 10px;border-radius:4px;font-size:11px;
white-space:nowrap}.badge.fail{border-color:var(--red);color:var(--red)}
.workspace{flex:1;display:grid;grid-template-columns:minmax(0,1.55fr) minmax(330px,1fr);gap:12px;padding:12px;min-height:0}
.column{display:flex;flex-direction:column;gap:12px;min-width:0}.panel{background:var(--panel);border:1px solid var(--line);
border-radius:6px;overflow:hidden;min-width:0}.panel-head{display:flex;justify-content:space-between;align-items:center;
padding:10px 12px;border-bottom:1px solid var(--line);font-size:11px;letter-spacing:.04em}
.panel-head span{color:var(--muted);font-weight:400}.canvas-wrap{position:relative;background:#181d1a}
canvas{display:block;width:100%;height:100%}.overview-wrap{height:calc(100vh - 180px);min-height:500px}
.follow-wrap{height:min(47vh,450px);min-width:0}
.map-legend{position:absolute;left:10px;top:10px;display:flex;flex-wrap:wrap;gap:5px 10px;max-width:calc(100% - 20px);
padding:5px 7px;background:rgba(12,16,14,.82);border-radius:3px;font-size:9px;color:var(--ink);pointer-events:none}
.map-legend span{display:inline-flex;align-items:center;gap:4px;white-space:nowrap}.map-legend i{width:8px;height:8px;display:block}
.telemetry{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:var(--line)}
.metric{background:var(--panel);padding:11px 12px;min-width:0}.metric .label{font-size:10px;color:var(--muted);
text-transform:uppercase;letter-spacing:.04em}.metric .value{font-size:17px;margin-top:5px;font-variant-numeric:tabular-nums;
white-space:nowrap}.bars{padding:10px 12px 12px;display:grid;gap:8px}
.bar-row{display:grid;grid-template-columns:62px 1fr 34px;gap:9px;align-items:center;font-size:10px;color:var(--muted)}
.track,.route-track{height:5px;background:var(--panel2);border-radius:2px;overflow:hidden}
.fill{height:100%;width:0%;background:var(--green)}.fill.brake{background:var(--amber)}
.route-track{height:6px;margin-top:8px}.route-fill{height:100%;width:0%;background:var(--cyan)}
.controls{display:grid;grid-template-columns:auto 1fr auto auto;gap:10px;align-items:center;padding:10px 12px;
background:var(--panel2);border-top:1px solid var(--line)}
button,select{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:4px;
padding:7px 11px;min-height:36px}button{cursor:pointer;min-width:66px}button:hover,select:hover{border-color:var(--cyan)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--cyan);outline-offset:2px}
input[type=range]{width:100%;accent-color:var(--cyan)}
.time{font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
@media(max-width:900px){.workspace{grid-template-columns:1fr}.overview-wrap{height:62vh;min-height:360px}
.follow-wrap{height:56vh}.controls{grid-template-columns:auto 1fr auto}.controls select{grid-column:3}.time{grid-column:2;grid-row:2}}
@media(max-width:520px){.masthead{align-items:flex-start}.workspace{padding:8px}.telemetry{grid-template-columns:repeat(2,1fr)}
.controls{grid-template-columns:auto 1fr}.controls select{grid-column:1}.time{grid-column:2;grid-row:1}}
</style>
</head>
<body>
<header class="masthead">
  <div><div class="title">GLOBAL MAP NAVIGATION REPLAY</div><div class="subtitle" id="sceneInfo"></div></div>
  <div class="badge" id="statusBadge">CLOSED LOOP</div>
</header>
<main class="workspace">
  <section class="panel">
    <div class="panel-head"><strong>ROUTE OVERVIEW</strong><span class="time" id="overviewScale"></span></div>
    <div class="canvas-wrap overview-wrap"><canvas id="overview" aria-label="Global route overview"></canvas><div class="map-legend" id="legendOverview" aria-hidden="true"></div></div>
  </section>
  <div class="column">
    <section class="panel">
      <div class="panel-head"><strong>VEHICLE FOLLOW</strong><span id="followLabel"></span></div>
      <div class="canvas-wrap follow-wrap"><canvas id="follow" aria-label="Vehicle follow view"></canvas><div class="map-legend" id="legendFollow" aria-hidden="true"></div></div>
    </section>
    <section class="panel">
      <div class="telemetry" aria-live="polite">
        <div class="metric"><div class="label">Speed</div><div class="value" id="speed">0.0 km/h</div></div>
        <div class="metric"><div class="label">Cross-track</div><div class="value" id="cross">0.00 m</div></div>
        <div class="metric"><div class="label">Remaining</div><div class="value" id="remaining">0.0 m</div></div>
        <div class="metric"><div class="label">Steering</div><div class="value" id="steer">+0.0 deg</div></div>
        <div class="metric"><div class="label">Max cross-track</div><div class="value" id="maxCross">0.00 m</div></div>
        <div class="metric"><div class="label">Goal error</div><div class="value" id="goalError">0.00 m</div></div>
      </div>
      <div class="bars">
        <div class="bar-row"><span>Throttle</span><div class="track"><div class="fill" id="throttleBar"></div></div><span id="throttleValue">0.00</span></div>
        <div class="bar-row"><span>Brake</span><div class="track"><div class="fill brake" id="brakeBar"></div></div><span id="brakeValue">0.00</span></div>
        <div><div class="track route-track"><div class="route-fill" id="routeBar"></div></div></div>
      </div>
    </section>
  </div>
</main>
<footer class="controls">
  <button type="button" id="play">Play</button>
  <input id="timeline" type="range" min="0" max="1000" value="0" aria-label="Replay time">
  <span class="time" id="timeLabel" aria-live="polite">0.00 / 0.00 s</span>
  <select id="rate" aria-label="Playback speed">
    <option value="0.5">0.5x</option><option value="1" selected>1x</option>
    <option value="2">2x</option><option value="4">4x</option>
  </select>
</footer>
<script>
const NAV = __NAV_DATA__;
const mapImage = new Image();
mapImage.src = "data:image/jpeg;base64," + NAV.map.image;
const route = NAV.route, trajectory = NAV.trajectory;
const overview = document.getElementById("overview"), follow = document.getElementById("follow");
const octx = overview.getContext("2d"), fctx = follow.getContext("2d");
let playing = false, currentTime = 0, lastFrame = 0;
const duration = trajectory[trajectory.length - 1][0];
const timeline = document.getElementById("timeline");
const playButton = document.getElementById("play");

function resize(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2), rect = canvas.getBoundingClientRect();
  const width = Math.max(1, Math.round(rect.width * dpr)), height = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {ctx, width: rect.width, height: rect.height};
}
function interpolation(time) {
  let lo = 0, hi = trajectory.length - 1;
  while (lo + 1 < hi) { const mid = (lo + hi) >> 1; if (trajectory[mid][0] <= time) lo = mid; else hi = mid; }
  const a = trajectory[lo], b = trajectory[Math.min(lo + 1, trajectory.length - 1)];
  const t = b[0] === a[0] ? 0 : Math.max(0, Math.min(1, (time - a[0]) / (b[0] - a[0])));
  const lerp = (x, y) => x + (y - x) * t;
  let dyaw = b[3] - a[3]; dyaw = Math.atan2(Math.sin(dyaw), Math.cos(dyaw));
  return {time: lerp(a[0], b[0]), x: lerp(a[1], b[1]), y: lerp(a[2], b[2]),
    yaw: a[3] + dyaw * t, speed: Math.max(0, lerp(a[4], b[4])), steering: lerp(a[5], b[5]),
    throttle: Math.max(0, Math.min(1, lerp(a[6], b[6]))), brake: Math.max(0, Math.min(1, lerp(a[7], b[7]))),
    route_s: lerp(a[8], b[8]), cross: lerp(a[9], b[9]), remaining: Math.max(0, lerp(a[10], b[10]))};
}
function setupView(ctx, w, h, state, mode) {
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#19201c"; ctx.fillRect(0, 0, w, h);
  let ppm, ox, oy;
  if (mode === "overview") {
    ppm = Math.min(w / NAV.map.width_m, h / NAV.map.height_m) * .96;
    ox = (w - NAV.map.width_m * ppm) / 2; oy = (h - NAV.map.height_m * ppm) / 2;
    ctx.drawImage(mapImage, ox, oy, NAV.map.width_m * ppm, NAV.map.height_m * ppm);
  } else {
    ppm = w / NAV.follow_width;
    ox = w / 2 - (state.x - NAV.map.min_x) * ppm;
    oy = h / 2 - (NAV.map.max_y - state.y) * ppm;
    ctx.drawImage(mapImage, ox, oy, NAV.map.width_m * ppm, NAV.map.height_m * ppm);
  }
  const pt = (x, y) => [ox + (x - NAV.map.min_x) * ppm, oy + (NAV.map.max_y - y) * ppm];
  ctx.strokeStyle = "rgba(152,169,156,.10)"; ctx.lineWidth = 1;
  const wx0 = NAV.map.min_x - ox / ppm, wx1 = wx0 + w / ppm;
  const wy1 = NAV.map.max_y + oy / ppm, wy0 = wy1 - h / ppm;
  for (let x = Math.floor(wx0 / 25) * 25; x <= wx1; x += 25) {
    const p = pt(x, 0); ctx.beginPath(); ctx.moveTo(p[0], 0); ctx.lineTo(p[0], h); ctx.stroke();
  }
  for (let y = Math.floor(wy0 / 25) * 25; y <= wy1; y += 25) {
    const p = pt(0, y); ctx.beginPath(); ctx.moveTo(0, p[1]); ctx.lineTo(w, p[1]); ctx.stroke();
  }
  return {pt, ppm};
}
function strokePath(ctx, pts, color, width, dash=[]) {
  if (pts.length < 2) return;
  ctx.save(); ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.setLineDash(dash); ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.strokeStyle = "#0c100e"; ctx.lineWidth = width + 4; ctx.stroke();
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke(); ctx.restore();
}
function pointOnRoute(s) {
  let i = 0; while (i + 1 < route.length - 1 && route[i + 1][2] < s) i++;
  const a = route[i], b = route[i + 1], t = Math.max(0, Math.min(1, (s - a[2]) / Math.max(b[2] - a[2], 1e-9)));
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}
function renderMapView(canvas, state, mode) {
  const {ctx, width: w, height: h} = resize(canvas);
  const {pt} = setupView(ctx, w, h, state, mode);
  ctx.save(); ctx.strokeStyle = "rgba(38,64,72,.62)"; ctx.lineCap = "round";
  for (let i = 0; i + 1 < route.length; i++) {
    const a = route[i], b = route[i + 1], pa = pt(a[0], a[1]), pb = pt(b[0], b[1]);
    ctx.lineWidth = Math.max(2, Math.min(a[3], b[3]) * 2 * (mode === "overview"
      ? Math.min(w / NAV.map.width_m, h / NAV.map.height_m) * .96 : w / NAV.follow_width));
    ctx.beginPath(); ctx.moveTo(...pa); ctx.lineTo(...pb); ctx.stroke();
  }
  ctx.restore();
  const planned = route.map(p => pt(p[0], p[1]));
  strokePath(ctx, planned, "rgba(86,198,207,.28)", 2, [7, 7]);
  const actual = trajectory.filter(p => p[0] <= state.time + 1e-9).map(p => pt(p[1], p[2]));
  actual.push(pt(state.x, state.y)); strokePath(ctx, actual, "#f2a848", 3);
  const start = pt(route[0][0], route[0][1]), goal = pt(route[route.length-1][0], route[route.length-1][1]);
  ctx.fillStyle = "#0c100e"; ctx.beginPath(); ctx.arc(start[0], start[1], 6, 0, 7); ctx.fill();
  ctx.fillStyle = "#6cc486"; ctx.beginPath(); ctx.arc(start[0], start[1], 4, 0, 7); ctx.fill();
  ctx.strokeStyle = "#f2a848"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(goal[0], goal[1], 7, 0, 7); ctx.stroke();
  const future = [pt(...pointOnRoute(state.route_s))];
  for (const p of route) if (p[2] + 1e-6 >= state.route_s) future.push(pt(p[0], p[1]));
  strokePath(ctx, future, "#56c6cf", 4);
  if (NAV.traffic.length) {
    let i = 0;
    while (i+1 < NAV.traffic.length && NAV.traffic[i+1][0] <= state.time) i++;
    for (const box of NAV.traffic[i][1]) {
      const poly = box.map(p => pt(...p));
      strokePath(ctx, [...poly, poly[0]], "#d498fb", 2);
    }
  }
  const c = Math.cos(state.yaw), s = Math.sin(state.yaw), l = NAV.vehicle.length_m, wd = NAV.vehicle.width_m;
  const corners = [[l/2,wd/2],[l/2,-wd/2],[-l/2,-wd/2],[-l/2,wd/2]].map(([lx,ly]) => pt(state.x + c*lx - s*ly, state.y + s*lx + c*ly));
  ctx.fillStyle = "#ecf0e7"; ctx.strokeStyle = "#0c100e"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(corners[0][0], corners[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0], corners[i][1]); ctx.closePath(); ctx.fill(); ctx.stroke();
  const center = pt(state.x, state.y), nose = pt(state.x + c*l*0.58, state.y + s*l*0.58);
  ctx.strokeStyle = "#56c6cf"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(...center); ctx.lineTo(...nose); ctx.stroke();
  const barM = mode === "overview" ? niceScale(110 / (mode === "overview" ? Math.min(w/NAV.map.width_m,h/NAV.map.height_m)*.96 : w/NAV.follow_width)) : 20;
  const barPx = barM * (mode === "overview" ? Math.min(w/NAV.map.width_m,h/NAV.map.height_m)*.96 : w/NAV.follow_width);
  ctx.fillStyle = "rgba(12,16,14,.86)"; ctx.fillRect(w-barPx-18, h-32, barPx+28, 24);
  ctx.strokeStyle = "#edf2eb"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(w-barPx-8,h-15); ctx.lineTo(w-8,h-15); ctx.stroke();
  ctx.fillStyle = "#edf2eb"; ctx.font = "11px monospace"; ctx.fillText(barM+" m", w-barPx-8, h-20);
}
function niceScale(v) { const p=10**Math.floor(Math.log10(Math.max(v,1))); return [1,2,5,10].map(x=>x*p).filter(x=>x<=v).pop() || 1; }
function update(time) {
  currentTime = Math.max(0, Math.min(duration, time));
  const state = interpolation(currentTime);
  if (NAV.traffic.length) {
    const frozen = currentTime > NAV.traffic[NAV.traffic.length-1][0];
    const info = document.getElementById("sceneInfo");
    info.textContent = NAV.frame+"  |  Offline world replay  |  "+(frozen ? "FROZEN FINAL FRAME" : "RECORDED OBJECTS");
    info.style.color = frozen ? "#f2a848" : "#d498fb";
  }
  renderMapView(overview, state, "overview"); renderMapView(follow, state, "follow");
  document.getElementById("speed").textContent = (state.speed*3.6).toFixed(1)+" km/h";
  document.getElementById("cross").textContent = Math.abs(state.cross).toFixed(2)+" m";
  document.getElementById("remaining").textContent = state.remaining.toFixed(1)+" m";
  document.getElementById("steer").textContent = (state.steering>=0?"+":"")+(state.steering*180/Math.PI).toFixed(1)+" deg";
  document.getElementById("maxCross").textContent = NAV.max_cross.toFixed(2)+" m";
  document.getElementById("goalError").textContent = NAV.goal_error.toFixed(2)+" m";
  document.getElementById("throttleBar").style.width = (state.throttle*100).toFixed(1)+"%";
  document.getElementById("brakeBar").style.width = (state.brake*100).toFixed(1)+"%";
  document.getElementById("throttleValue").textContent = state.throttle.toFixed(2);
  document.getElementById("brakeValue").textContent = state.brake.toFixed(2);
  document.getElementById("routeBar").style.width = Math.min(100, state.route_s/NAV.route_length*100).toFixed(1)+"%";
  document.getElementById("timeLabel").textContent = currentTime.toFixed(2)+" / "+duration.toFixed(2)+" s";
  timeline.value = duration > 0 ? Math.round(currentTime/duration*1000) : 0;
  const reached = NAV.simulation_ok && currentTime >= duration - .05;
  document.getElementById("statusBadge").textContent = reached ? "REACHED" : NAV.simulation_ok ? "CLOSED LOOP" : "SIMULATION FAILED";
  document.getElementById("statusBadge").classList.toggle("fail", !NAV.simulation_ok);
}
function frame(now) {
  if (playing) {
    const dt = Math.min(.1, (now-lastFrame)/1000 || 0), rate = Number(document.getElementById("rate").value);
    let next = currentTime + dt*rate;
    if (next >= duration) { next = duration; playing = false; playButton.textContent = "Play"; }
    update(next);
  }
  lastFrame = now; requestAnimationFrame(frame);
}
playButton.addEventListener("click", () => { if(currentTime>=duration-.01) currentTime=0; playing=!playing; playButton.textContent=playing?"Pause":"Play"; lastFrame=performance.now(); });
timeline.addEventListener("input", () => { playing=false; playButton.textContent="Play"; update(Number(timeline.value)/1000*duration); });
document.getElementById("rate").addEventListener("change", () => { lastFrame=performance.now(); });
window.addEventListener("resize", () => update(currentTime));
mapImage.addEventListener("load", () => update(0));
document.getElementById("sceneInfo").textContent = NAV.frame+"  |  "+NAV.route_length.toFixed(1)+" m planned  |  "+duration.toFixed(1)+" s closed-loop";
document.getElementById("overviewScale").textContent = "Fit view";
document.getElementById("followLabel").textContent = NAV.follow_width+" m window";
const legend = NAV.legend.map(item => `<span><i style="background:${item.color}"></i>${item.label}</span>`).join("");
document.getElementById("legendOverview").innerHTML = legend;
document.getElementById("legendFollow").innerHTML = legend;
if (mapImage.complete) update(0); else mapImage.onload = () => update(0);
requestAnimationFrame(frame);
</script>
</body>
</html>
"""


def write_html(path, raster, route, trajectory, summary, follow_width, traffic):
    loop = summary.get("closed_loop", {})
    route_summary = summary.get("route", {})
    vehicle = summary.get("vehicle", {})
    payload = {
        "frame": raster.frame,
        "traffic": traffic,
        "map": {
            "image": encode_map_jpeg(raster),
            "min_x": raster.min_x, "min_y": raster.min_y,
            "max_x": raster.max_x, "max_y": raster.max_y,
            "width_m": raster.width_m, "height_m": raster.height_m,
            "resolution_m": raster.resolution,
        },
        "follow_width": follow_width,
        "route_length": float(route_summary.get("length_m", route[-1].arc)),
        "simulation_ok": bool(loop.get("reached", True)) and not bool(loop.get("collision", False)),
        "max_cross": float(loop.get("max_cross_track_m", 0.0)),
        "goal_error": float(loop.get("goal_error_m", 0.0)),
        "vehicle": {
            "length_m": float(vehicle.get("length_m", 4.5)),
            "width_m": float(vehicle.get("width_m", 1.9)),
        },
        "legend": [
            {"label": label, "color": "#%02x%02x%02x" % (color[2], color[1], color[0])}
            for label, color in LEGEND
        ],
        "route": [[round(p.x, 4), round(p.y, 4), round(p.arc, 4),
                   round(p.clearance, 4)] for p in route],
        "trajectory": [[round(p.time, 4), round(p.x, 4), round(p.y, 4),
                        round(p.yaw, 5), round(p.speed, 4), round(p.steering, 5),
                        round(p.throttle, 4), round(p.brake, 4), round(p.route_s, 4),
                        round(p.cross_track, 4), round(p.remaining, 4)] for p in trajectory],
    }
    encoded = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(HTML_TEMPLATE.replace("__NAV_DATA__", encoded), encoding="utf-8")


def render(database, route_path, trajectory_path, output, *, summary_path=None,
           fps=30, follow_width=64.0, max_map_width=2400, map_scale=8.0,
           make_video=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    route = load_route(route_path)
    trajectory = load_trajectory(trajectory_path, route)
    auto_summary = Path(trajectory_path).resolve().parent / "summary.json"
    if summary_path is None and auto_summary.exists():
        summary_path = auto_summary
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as db:
        meta = db.execute("SELECT frame,res FROM metadata WHERE id=1").fetchone()
        if meta is None:
            raise ValueError("Global map metadata is missing")
    summary = load_summary(summary_path, meta[0], float(meta[1]))
    raster = rasterize_map(database, route, max_map_width, map_scale)
    renderer = VideoRenderer(raster, route, trajectory, summary, follow_width)
    preview_time = trajectory[0].time + (trajectory[-1].time - trajectory[0].time) * 0.58
    preview_state = interpolate_state(trajectory, preview_time)
    preview = renderer.render(preview_state)
    if not cv2.imwrite(str(output / "preview.png"), preview):
        raise RuntimeError("Could not write preview.png")
    frames = 0
    video_path = None
    if make_video:
        video_path = output / "navigation.mp4"
        frames = write_video(renderer, trajectory, video_path, fps)
        if not video_path.is_file() or video_path.stat().st_size == 0:
            raise RuntimeError("Navigation video was not written")
    html_path = output / "navigation.html"
    write_html(html_path, raster, route, trajectory, summary, follow_width, renderer.traffic)
    manifest = {
        "database": str(Path(database)),
        "frame": raster.frame,
        "route_points": len(route),
        "trajectory_steps": len(trajectory),
        "duration_s": trajectory[-1].time - trajectory[0].time,
        "map_scale_px_per_m": raster.scale,
        "map_image_px": [raster.image.shape[1], raster.image.shape[0]],
        "follow_width_m": follow_width,
        "preview": "preview.png",
        "html": "navigation.html",
        "video": video_path.name if video_path else None,
        "video_frames": frames,
        "fps": fps if make_video else None,
    }
    (output / "visualization.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"rendered frame={raster.frame} route={len(route)} trajectory={len(trajectory)} "
          f"video_frames={frames} output={output}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--follow-width", type=float, default=64.0)
    parser.add_argument("--max-map-width", type=int, default=2400)
    parser.add_argument("--map-scale", type=float, default=8.0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if not 5 <= args.fps <= 60 or not 20 <= args.follow_width <= 200:
        parser.error("fps must be 5..60 and follow-width must be 20..200")
    if not 600 <= args.max_map_width <= 8000 or not 1 <= args.map_scale <= 20:
        parser.error("map size limits are out of range")
    try:
        render(args.database, args.route, args.trajectory, args.output,
               summary_path=args.summary, fps=args.fps,
               follow_width=args.follow_width, max_map_width=args.max_map_width,
               map_scale=args.map_scale, make_video=not args.no_video)
    except Exception as error:
        print(f"render_navigation: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
