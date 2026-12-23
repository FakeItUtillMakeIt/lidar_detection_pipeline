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


# geometry_tiles stores actual world XYZ, intensity and one observation per
# distinct scan. The 10 cm cell is only an index, never an exported position.
SAMPLE = np.dtype([("xyz", "<f4", 3), ("intensity", "<f4"), ("frames", "<u4")])
GEOMETRY = np.dtype(VERTEX.descr[:2] + SAMPLE.descr[1:])
SURFACE = np.dtype(VERTEX.descr + SAMPLE.descr[1:])


def write_ply_header(f, count, extra=""):
    f.write(f"""ply
format binary_little_endian 1.0
element vertex {count}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
{extra}end_header
""".encode("ascii"))


def sample_tiles(db, minimum):
    for x, y, z, data in db.execute("SELECT x,y,z,samples FROM geometry_tiles ORDER BY x,y,z"):
        samples = np.frombuffer(data, SAMPLE)
        if minimum > 1:
            samples = samples[samples["frames"] >= minimum]
        if not len(samples):
            continue
        fine = np.floor(samples["xyz"].astype(float)*10)
        if (not np.all(np.isfinite(fine)) or not np.all(np.isfinite(samples["intensity"]))
                or not np.all(samples["frames"])):
            raise ValueError("Invalid geometry sample")
        origin = np.array([x, y, z]) * SHAPE
        local = fine.astype(np.int64) // 4 - origin
        if not ((local >= 0) & (local < SHAPE)).all():
            raise ValueError("Geometry sample outside its tile")
        yield (x, y, z), local, samples


def support_mask(db, minimum):
    # Keep only bit-packed coarse masks, independent of fine cloud density.
    masks = {}
    count = 0
    for key, local, samples in sample_tiles(db, minimum):
        count += len(samples)
        occupied = np.zeros(SHAPE, bool)
        occupied[tuple(local.T)] = True
        masks[key] = np.packbits(occupied)
    return masks, count


def neighborhood(masks, key):
    # Populate a one-cell halo including diagonal neighbours at negative indices.
    halo = np.zeros((34, 34, 18), np.uint8)
    for offset in np.ndindex(3, 3, 3):
        delta = np.array(offset) - 1
        data = masks.get(tuple(key + delta))
        if data is None:
            continue
        src, dst = [], []
        for d in delta:
            src.append((slice(-1, None), slice(None), slice(0, 1))[d+1])
            dst.append((slice(0, 1), slice(1, -1), slice(-1, None))[d+1])
        halo[tuple(dst)] = np.unpackbits(data).reshape(SHAPE)[tuple(src)]
    xy = cv2.dilate(halo, np.ones((3, 3), np.uint8))[1:-1, 1:-1]
    return (xy[:, :, :-2] | xy[:, :, 1:-1] | xy[:, :, 2:]).astype(bool)


def measured_layers(db, out, lo, stride, bev, path, res, frame, minimum):
    masks, count = support_mask(db, minimum)
    extra = "property float intensity\nproperty uint observations\n"
    tagged = repeated = 0
    with (out / "geometry.ply").open("wb") as raw, (out / "semantic_surface.ply").open("wb") as surface:
        write_ply_header(raw, count, extra)
        write_ply_header(surface, count, "property uchar label\n" + extra)
        for key, local, samples in sample_tiles(db, minimum):
            pts = np.empty(len(samples), SURFACE)
            for field in SAMPLE.names:
                pts[field] = samples[field]
            gray = np.clip(48 + 36*np.sqrt(pts["intensity"].clip(0)), 48, 245).astype(np.uint8)
            pts["rgb"] = gray[:, None]
            raw.write(pts[list(GEOMETRY.names)].astype(GEOMETRY).tobytes())
            # Same cell only. Never assign a nearby wall label across an empty gap.
            row = db.execute("SELECT labels FROM tiles WHERE x=? AND y=? AND z=?", key).fetchone()
            pts["label"] = 0 if row is None else np.frombuffer(row[0], np.uint8).reshape(SHAPE)[tuple(local.T)]
            known = pts["label"] != 0
            pts["rgb"][known] = RGB[GROUP[pts["label"][known]]]
            surface.write(pts.tobytes())
            tagged += known.sum()
            repeated += (pts["frames"] >= 2).sum()

    supported = 0
    with (out / "lidar_neighborhood.ply").open("wb") as f:
        # Fixed-width count permits streaming without a second pass.
        write_ply_header(f, f"{0:20d}", "property uchar label\n")
        for origin, labels in tiles(db):
            mask = neighborhood(masks, origin // SHAPE)
            selected = np.where(mask, labels, 0)
            ijk = np.argwhere(selected)
            if not len(ijk):
                continue
            points = np.empty(len(ijk), VERTEX)
            points["xyz"] = (origin + ijk + .5) * res
            points["label"] = selected[tuple(ijk.T)]
            points["rgb"] = RGB[GROUP[points["label"]]]
            f.write(points.tobytes())
            supported += len(ijk)
            x, y = ((origin[:2] + ijk[:, :2] - lo) // stride).T
            np.maximum.at(bev, (y, x), GROUP[points["label"]])
        f.seek(0)
        write_ply_header(f, f"{supported:20d}", "property uchar label\n")
    stats = (f"{count:,} returns at 0.1 m    /    {tagged:,} labelled    /    "
             f"{repeated:,} seen again    /    {supported:,} supported voxels")
    overview(bev, lo * res, stride * res, path, f"LIDAR SUPPORT    min {minimum}    {frame[:36]}", stats,
             out / "global_map.png")
    print(stats)


def stored_colors(db, points, minimum):
    """Consume matching surface records in tile order, including legacy tiles."""
    offset = 0
    for data, colors in db.execute("SELECT samples,colors FROM geometry_tiles LEFT JOIN rgb_tiles "
                                   "USING(x,y,z) ORDER BY x,y,z"):
        samples = np.frombuffer(data, SAMPLE)
        keep = samples["frames"] >= minimum
        end = offset + np.count_nonzero(keep)
        tile = points[offset:end].copy()
        gray = np.clip(48 + 36*np.sqrt(tile["intensity"].clip(0)), 48, 245).astype(np.uint8)
        tile["rgb"] = gray[:, None]
        valid = np.zeros(len(tile), bool)
        if colors is not None:
            if len(colors) != len(samples)*4:
                raise ValueError("RGB and geometry tile sizes differ")
            rgba = np.frombuffer(colors, np.uint8).reshape(-1, 4)[keep]
            valid = rgba[:, 3] > 0
            tile["rgb"][valid] = rgba[valid, :3]
        yield tile, valid
        offset = end
    if offset != len(points):
        raise ValueError("RGB sample count mismatch")


def rgb_layers(db, out, scene, minimum=1):
    path = out / "semantic_surface.ply"
    with path.open("rb") as f:
        if not any(line == b"end_header\n" for line in f):
            raise ValueError("Missing surface header")
        offset = f.tell()
    if path.stat().st_size == offset:
        raise ValueError("No measured points for RGB export")
    points = np.memmap(path, dtype=SURFACE, mode="c", offset=offset)
    if scene is None:
        chunks = stored_colors(db, points, minimum)
    else:
        if __package__:
            from .surface_rgb import colorize
        else:
            from surface_rgb import colorize
        chunks = [(points, colorize(db, scene, points))]
    colored = 0
    extra = "property float intensity\nproperty uint observations\nproperty uchar rgb_valid\n"
    with (out / "rgb_surface.ply").open("wb") as raw, (out / "semantic_rgb_surface.ply").open("wb") as tagged:
        write_ply_header(raw, len(points), extra)
        write_ply_header(tagged, len(points), "property uchar label\n" + extra)
        for tile, valid in chunks:
            colored += int(valid.sum())
            for f, base in [(raw, GEOMETRY), (tagged, SURFACE)]:
                vertices = np.empty(len(tile), np.dtype(base.descr + [("rgb_valid", "u1")]))
                for field in base.names:
                    vertices[field] = tile[field]
                vertices["rgb_valid"] = valid
                vertices.tofile(f)
    source = "Reprojected" if scene is not None else "Stored"
    print(f"{source} RGB    /    {colored:,} of {len(points):,} points ({colored/len(points):.2%})")


def export(db, out, minimum=1, rgb_scene=None):
    if minimum < 1:
        raise ValueError("Minimum observation count must be positive")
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
        write_ply_header(f, count, "property uchar label\n")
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
    layered = (db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='geometry_tiles'").fetchone()
               and db.execute("SELECT 1 FROM geometry_tiles LIMIT 1").fetchone())
    if layered:
        measured_layers(db, out, lo, stride, np.zeros_like(bev), path, res, frame, minimum)
        stored = (db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rgb_tiles'").fetchone()
                  and db.execute("SELECT 1 FROM rgb_tiles LIMIT 1").fetchone())
        if stored or rgb_scene is not None:
            rgb_layers(db, out, rgb_scene, minimum)
    elif minimum > 1 or rgb_scene is not None:
        raise ValueError("This map has no recorded LiDAR geometry")
    db.commit()
    distance = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    stats = (f"{count:,} voxels    /    {res:g} m resolution    /    "
             f"Run {run}    /    {len(path)} poses    /    {distance:.1f} m travelled")
    overview(bev, lo * res, stride * res, path, f"STATIC MAP     {frame[:55]}",
             stats, out / ("semantic_occupancy.png" if layered else "global_map.png"))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-observations", type=int, default=1,
                        help="Minimum distinct scans per 10 cm cell for LiDAR-derived outputs")
    parser.add_argument("--rgb-scene", type=Path, help="Matching camera scene with cameras.json and pointcloud/")
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        export(connection, args.output, args.min_observations, args.rgb_scene)
