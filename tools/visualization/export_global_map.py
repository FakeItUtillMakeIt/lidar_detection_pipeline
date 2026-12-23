#!/usr/bin/env python3
"""Export a consistent snapshot of a version 1 global map, one tile at a time."""
import argparse
import csv
from pathlib import Path
import sqlite3

import cv2
import numpy as np

SHAPE = (32, 32, 16)
# Project each column by priority so road surfaces cannot hide structures.
GROUP = np.array([0] * 9 + [2, 1, 1, 1, 4, 4, 3, 4, 1, 4, 4], np.uint8)
RGB = np.array([(15, 24, 36), (60, 75, 93), (84, 113, 141),
                (94, 167, 129), (205, 214, 221)], np.uint8)
VERTEX = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3), ("label", "u1")])


def tiles(db):
    for x, y, z, data in db.execute("SELECT x,y,z,labels FROM tiles ORDER BY x,y,z"):
        labels = np.frombuffer(data, np.uint8).reshape(SHAPE)
        if labels.max() >= len(GROUP) or np.any((labels != 0) & (labels < 9)):
            raise ValueError(f"Unexpected static label in tile {(x, y, z)}")
        yield np.array([x, y, z]) * SHAPE, labels


def overview(bev, lo, step, path, title, subtitle, output):
    width, height = 1520, 880
    scale = min(width / bev.shape[1], height / bev.shape[0])
    img = np.full((height + 160, width + 80, 3), (36, 24, 15), np.uint8)
    raster = cv2.resize(RGB[bev[::-1], ::-1], None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_NEAREST)
    h, w = raster.shape[:2]
    left, top = 40 + (width - w) // 2, 100 + (height - h) // 2
    img[top:top+h, left:left+w] = raster
    white, cyan, orange = (242, 240, 227), (244, 222, 42), (50, 154, 255)
    ink = (24, 16, 8)

    def text(s, x, y, size=.6, color=white, thickness=1):
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size,
                    color, thickness, cv2.LINE_AA)

    text(title, 40, 47, .92, white, 2)
    text(subtitle, 40, 79, .58, (196, 170, 142))
    text("+X RIGHT     +Y UP", 1340, 48, .56)
    pts = np.rint((path - lo) * (scale / step) * [1, -1] + [left, top+h]).astype(np.int32)
    for color, thick in [(ink, 9), (cyan, 4)]:
        cv2.polylines(img, [pts], False, color, thick, cv2.LINE_AA)
    for pt, color in [(pts[0], cyan), (pts[-1], orange)]:
        cv2.circle(img, pt, 11, ink, -1, cv2.LINE_AA)
        cv2.circle(img, pt, 7, color, -1, cv2.LINE_AA)
    for i, (name, color) in enumerate(zip(
            ["Ground", "Road", "Vegetation", "Structure", "Start", "End"],
            [tuple(map(int, c[::-1])) for c in RGB[1:]] + [cyan, orange])):
        x = 52 + i*180
        cv2.circle(img, (x, 1010), 7, color, -1, cv2.LINE_AA)
        text(name, x+18, 1017)
    meters = 10 ** np.floor(np.log10(200 * step / scale))
    length = round(meters * scale / step)
    cv2.line(img, (1550-length, 1010), (1550, 1010), white, 3)
    text(f"{meters:g} m", 1440-length, 1017)
    if not cv2.imwrite(str(output), img):
        raise OSError(output)


def export(db, out):
    db.execute("BEGIN")
    version, frame, res = db.execute("SELECT version,frame,res FROM metadata WHERE id=1").fetchone()
    if version != 1 or not np.isfinite(res) or res <= 0:
        raise ValueError("Unsupported global map version or resolution")
    run = db.execute("SELECT max(run) FROM poses").fetchone()[0]
    if run is None:
        raise ValueError("No saved trajectory")
    out.mkdir(parents=True, exist_ok=True)
    path = []
    with (out / "trajectory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "frame", "stamp_ns", "x", "y", "z", "yaw"])
        for row in db.execute("SELECT run,frame,stamp_ns,x,y,z,yaw FROM poses ORDER BY run,frame"):
            writer.writerow(row)
            if row[0] == run:
                path.append(row[3:5])
    path = np.array(path)
    lo = np.floor(path.min(axis=0) / res).astype(np.int64)
    hi = np.floor(path.max(axis=0) / res).astype(np.int64)
    count = 0
    for origin, labels in tiles(db):
        count += np.count_nonzero(labels)
        xy = np.argwhere(labels.any(axis=2)) + origin[:2]
        if xy.size:
            lo = np.minimum(lo, xy.min(axis=0))
            hi = np.maximum(hi, xy.max(axis=0))
    stride = max(1, int(np.ceil(max(hi - lo + 1) / 2048)))
    bev = np.zeros(((hi - lo) // stride + 1)[::-1], np.uint8)
    with (out / "global_map.ply").open("wb") as f:
        f.write(f"""ply
format binary_little_endian 1.0
element vertex {count}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property uchar label
end_header
""".encode("ascii"))
        for origin, labels in tiles(db):
            ijk = np.argwhere(labels)
            vertices = np.empty(len(ijk), VERTEX)
            vertices["xyz"] = (origin + ijk + .5) * res
            vertices["label"] = labels[tuple(ijk.T)]
            vertices["rgb"] = RGB[GROUP[vertices["label"]]]
            f.write(vertices.tobytes())
            xy = np.argwhere(labels.any(axis=2))
            x, y = ((xy + origin[:2] - lo) // stride).T
            np.maximum.at(bev, (y, x), GROUP[labels].max(axis=2)[tuple(xy.T)])
    db.commit()
    distance = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    stats = (f"{count:,} voxels    /    {res:g} m resolution    /    "
             f"Run {run}    /    {len(path)} poses    /    {distance:.1f} m travelled")
    overview(bev, lo * res, stride * res, path, f"STATIC MAP     {frame[:55]}",
             stats, out / "global_map.png")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        export(connection, args.output)
