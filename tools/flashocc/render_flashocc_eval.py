#!/usr/bin/env python3
"""Offline FlashOCC evaluation videos for nuScenes scene-0103.

Inputs (already produced before running this script):
  - FlashOCC predictions: <flashocc-root>/data/occ3d_mini/test_results_all.pkl
    (200x200x16 @ 0.4 m, 18 classes, matched to prepared frames by timestamp)
  - prepared nuScenes scene manifest/images: <prepared-scene>/cameras.json
  - SSC-RS baseline and FlashOCC pipeline temporal BEV PNGs under build/out/
    (produced by pipeline_sscrs_nuscenes_* and pipeline_flashocc_nuscenes_*)

Outputs (under --out-dir):
  - flashocc_vs_sscrs_scene0103.mp4 : 6 cameras + 3D textured occupancy +
      SSC-RS / FlashOCC semantic and 6-camera-colored temporal BEV comparison
  - flashocc_scene0103_3d_colored.mp4 : CAM_FRONT + semantic 3D occupancy +
      camera-textured 3D occupancy (novel chase view, ray-cast voxel renderer)
  - contact_sheet.png : representative frame 20 comparison + 3D stills
  - stills/compare_frame020.png, stills/3d_frame020.png

Offline-only tool; not part of the C++ runtime.
"""
import argparse
import json
import math
import os
import pickle
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FLASHOCC_CLASSES = [
    "others", "barrier", "bicycle", "bus", "car", "construction_vehicle",
    "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck",
    "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade",
    "vegetation", "free",
]
FLASHOCC_PALETTE_HEX = [
    "#000000", "#ff9e00", "#0000e6", "#2f4f4f", "#dc143c", "#ff4500",
    "#ff8c00", "#e99646", "#ff3d63", "#708090", "#deb887", "#00af00",
    "#a52a2a", "#00cfbf", "#4b004b", "#ff0000", "#7f7f7f", "#e8e8e8",
]
FLASHOCC_RGB = np.array(
    [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in FLASHOCC_PALETTE_HEX],
    dtype=np.uint8,
)

FO_W, FO_H, FO_D = 200, 200, 16
FO_RES = 0.4
FO_ORIGIN = np.array([-40.0, -40.0, -1.0], dtype=np.float64)
XS = FO_ORIGIN[0] + (np.arange(FO_W) + 0.5) * FO_RES
YS = FO_ORIGIN[1] + (np.arange(FO_H) + 0.5) * FO_RES
ZS = FO_ORIGIN[2] + (np.arange(FO_D) + 0.5) * FO_RES

# Virtual chase camera in FlashOCC ego frame (x forward, y left, z up).
CHASE_POS = (-2.0, 0.0, 11.0)
CHASE_TARGET = (20.0, 0.0, 0.0)
CHASE_FOV = 58.0

FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def load_font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def load_lidar_translation(version, dataroot, scene, explicit):
    if explicit is not None:
        vals = [float(v) for v in explicit]
        if len(vals) != 3:
            raise SystemExit("--lidar-translation expects 3 values")
        return np.asarray(vals, dtype=np.float64)
    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError as exc:
        raise SystemExit(
            "nuscenes devkit not available; pass --lidar-translation x y z"
        ) from exc
    nusc = NuScenes(version=version, dataroot=str(dataroot), verbose=False)
    scene_tok = nusc.field2token("scene", "name", scene)[0]
    first = nusc.get("scene", scene_tok)["first_sample_token"]
    sample = nusc.get("sample", first)
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    return np.asarray(cs["translation"], dtype=np.float64)


def load_scene_frames(args, t_el):
    data_root = Path(args.flashocc_root) / "data" / "occ3d_mini"
    infos = pickle.load(open(data_root / "bevdetv2-nuscenes_infos_mini_all.pkl", "rb"))["infos"]
    preds = pickle.load(open(data_root / "test_results_all.pkl", "rb"))
    if len(infos) != len(preds):
        raise SystemExit(f"infos ({len(infos)}) != preds ({len(preds)})")
    by_ts = {
        info["timestamp"]: (info, np.asarray(preds[i], dtype=np.uint8))
        for i, info in enumerate(infos)
        if info.get("scene_name") == args.scene
    }
    manifest = json.load(open(Path(args.prepared_scene) / "cameras.json"))
    frames = manifest["frames"]
    out = []
    for frame_spec in frames:
        fid = int(frame_spec["frame_id"])
        ts = int(frame_spec["timestamp"])
        if ts not in by_ts:
            raise SystemExit(f"no FlashOCC prediction for frame {fid} timestamp {ts}")
        info, pred = by_ts[ts]
        if pred.shape != (FO_W, FO_H, FO_D):
            raise SystemExit(f"unexpected prediction shape {pred.shape}")
        out.append({
            "frame_id": fid,
            "timestamp": ts,
            "frame_spec": frame_spec,
            "info": info,
            "occ": pred,
            "t_el": [float(v) for v in t_el],
        })
    return out


def frame_miou(pred, gt, mask):
    p = pred[mask].astype(np.int64)
    g = gt[mask].astype(np.int64)
    hist = np.bincount(18 * g + p, minlength=324).reshape(18, 18)
    den = hist.sum(1) + hist.sum(0) - np.diag(hist)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.diag(hist) / den
    return float(np.nanmean(iou[:17]) * 100.0)


def camera_color_grid(occ, frame_spec, prepared_dir, t_el, img_cache):
    """Color each occupied FlashOCC voxel from the nearest camera seeing its center."""
    ix, iy, iz = np.nonzero(occ != 17)
    if len(ix) == 0:
        return FLASHOCC_RGB[occ].copy()
    n = len(ix)
    pts = np.empty((n, 4), dtype=np.float64)
    pts[:, 0] = XS[ix] - t_el[0]
    pts[:, 1] = YS[iy] - t_el[1]
    pts[:, 2] = ZS[iz] - t_el[2]
    pts[:, 3] = 1.0
    best_depth = np.full(n, np.inf)
    best_rgb = np.zeros((n, 3), dtype=np.uint8)
    have = np.zeros(n, dtype=bool)
    for cam in frame_spec["cameras"]:
        proj = np.asarray(cam["projection"], dtype=np.float64).reshape(3, 4)
        uv = pts @ proj.T
        depth = uv[:, 2]
        safe = np.where(depth > 1e-6, depth, 1.0)
        u = uv[:, 0] / safe
        v = uv[:, 1] / safe
        key = str(Path(prepared_dir) / cam["image"])
        if key not in img_cache:
            img = np.asarray(Image.open(key).convert("RGB"))
            # Sky / overexposed-cloud mask (upper image region, bright and neutral).
            # FlashOCC can predict tall manmade voxels where the camera sees sky;
            # do not paint those voxels with sky color.
            h, w = img.shape[:2]
            bright = img.min(axis=2) > 195
            neutral = (img.max(axis=2).astype(np.int16) -
                       img.min(axis=2).astype(np.int16)) < 40
            sky = bright & neutral
            sky[int(0.55 * h):, :] = False
            img_cache[key] = (img, sky)
        img, sky = img_cache[key]
        h, w = img.shape[:2]
        ok = ((depth > 0.2) & (u >= 0) & (u < w) & (v >= 0) & (v < h) &
              (depth < best_depth))
        if not ok.any():
            continue
        ui = np.clip(u[ok].astype(np.int32), 0, w - 1)
        vi = np.clip(v[ok].astype(np.int32), 0, h - 1)
        not_sky = ~sky[vi, ui]
        idx_ok = np.nonzero(ok)[0][not_sky]
        if len(idx_ok) == 0:
            continue
        best_rgb[idx_ok] = img[vi[not_sky], ui[not_sky]]
        best_depth[idx_ok] = depth[idx_ok]
        have[idx_ok] = True
    # Untextured / occluded / sky-projected voxels use a dark neutral shade;
    # the semantic 3D view shows class colors for the full grid.
    col = np.empty(occ.shape + (3,), dtype=np.uint8)
    col[:] = (44, 44, 50)
    col[ix[have], iy[have], iz[have]] = best_rgb[have]
    return col


def render_raycast(occ, col, cam_pos, target, width, height, fov_deg,
                   max_dist=65.0, step=0.3, bg=(12, 12, 16)):
    """Ray-cast the FlashOCC voxel grid from a virtual perspective camera."""
    cam = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    focal = (height * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    xs = (np.arange(width) + 0.5 - width * 0.5) / focal
    ys = (height * 0.5 - (np.arange(height) + 0.5)) / focal
    dirs = (fwd[None, None, :] + xs[None, :, None] * right[None, None, :] +
            ys[:, None, None] * up[None, None, :])
    dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)

    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = bg
    occ_mask = np.zeros((FO_W + 2, FO_H + 2, FO_D + 2), dtype=bool)
    occ_mask[1:-1, 1:-1, 1:-1] = occ != 17
    col_flat = np.ascontiguousarray(col).reshape(-1, 3)
    light = np.array([0.35, 0.2, 0.9])
    light /= np.linalg.norm(light)

    active = np.ones((height, width), dtype=bool)
    inv_res = 1.0 / FO_RES
    nsteps = int(math.ceil(max_dist / step))
    offsets = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for s in range(1, nsteps + 1):
        if not active.any():
            break
        t = s * step
        pts = cam[None, None, :] + t * dirs
        idx = np.floor((pts - FO_ORIGIN[None, None, :]) * inv_res).astype(np.int32)
        inside = ((idx[..., 0] >= 0) & (idx[..., 0] < FO_W) &
                  (idx[..., 1] >= 0) & (idx[..., 1] < FO_H) &
                  (idx[..., 2] >= 0) & (idx[..., 2] < FO_D))
        cand = active & inside
        yy, xx = np.nonzero(cand)
        if len(yy) == 0:
            continue
        ii = idx[yy, xx]
        hit = occ_mask[ii[:, 0] + 1, ii[:, 1] + 1, ii[:, 2] + 1]
        hy = yy[hit]
        hx = xx[hit]
        hi = ii[hit]
        if len(hy) == 0:
            continue
        flat = (hi[:, 0] * FO_W + hi[:, 1]) * FO_D + hi[:, 2]
        base = col_flat[flat].astype(np.float32)
        p0 = np.stack([hi[:, 0] + 1, hi[:, 1] + 1, hi[:, 2] + 1], axis=1)
        rays = dirs[hy, hx]
        best_dot = np.full(len(hy), -np.inf)
        best_n = np.zeros((len(hy), 3), dtype=np.float32)
        for nrm in offsets:
            nn = p0 + np.asarray(nrm, dtype=np.int32)
            exposed = ~occ_mask[nn[:, 0], nn[:, 1], nn[:, 2]]
            dot = -(rays @ np.asarray(nrm, dtype=np.float64))
            better = exposed & (dot > best_dot)
            best_dot[better] = dot[better]
            best_n[better] = nrm
        shade = 0.55 + 0.45 * np.clip(best_n @ light, 0.0, 1.0)
        img[hy, hx] = np.clip(base * shade[:, None], 0, 255).astype(np.uint8)
        active[hy, hx] = False
    return img


def _render_3d_job(job):
    frame, prepared_dir = job
    occ = frame["occ"]
    frame_spec = frame["frame_spec"]
    t_el = np.asarray(frame["t_el"], dtype=np.float64)
    img_cache = {}
    color_grid = camera_color_grid(occ, frame_spec, prepared_dir, t_el, img_cache)
    tex = render_raycast(occ, color_grid, CHASE_POS, CHASE_TARGET, 960, 540, CHASE_FOV)
    sem_grid = FLASHOCC_RGB[occ]
    sem = render_raycast(occ, sem_grid, CHASE_POS, CHASE_TARGET, 640, 360, CHASE_FOV)
    return frame["frame_id"], tex, sem


def crop_resize(im, size):
    return im.resize(size, Image.Resampling.LANCZOS)


def draw_label(draw, xy, text, font, fill=(235, 235, 240), stroke=2):
    draw.text(xy, text, font=font, fill=fill, stroke_width=stroke,
              stroke_fill=(0, 0, 0))


def load_prepared_cameras(prepared_dir, frame_spec, target_size):
    out = {}
    for cam in frame_spec["cameras"]:
        im = Image.open(Path(prepared_dir) / cam["image"]).convert("RGB")
        out[cam["name"]] = crop_resize(im, target_size)
    return out


# Union content bounding box of all temporal BEV PNGs (640x640 canvas).
BEV_CROP_BOX = (0, 109, 640, 543)  # 640x434


def compose_compare(frame, tex3d, miou, dirs, fonts):
    W, H = 1920, 760
    canvas = Image.new("RGB", (W, H), (16, 16, 20))
    draw = ImageDraw.Draw(canvas)
    fid = frame["frame_id"]
    nframes = frame["nframes"]
    t_sec = frame["t_sec"]
    header = (f"FlashOCC (6-cam) vs SSC-RS + 6-camera coloring  |  nuScenes {frame['scene']}  |  "
              f"frame {fid + 1}/{nframes}  (t={t_sec:.1f}s)  |  FlashOCC frame mIoU {miou:.2f}%")
    draw.text((14, 8), header, font=fonts["title"], fill=(242, 242, 246))

    top_y = 40
    # 6-camera 3x2 grid (left)
    cams = load_prepared_cameras(frame["prepared_dir"], frame["frame_spec"], (320, 180))
    cam_order = [
        ("CAM_FRONT_LEFT", 0, 0), ("CAM_FRONT", 1, 0), ("CAM_FRONT_RIGHT", 2, 0),
        ("CAM_BACK_LEFT", 0, 1), ("CAM_BACK", 1, 1), ("CAM_BACK_RIGHT", 2, 1),
    ]
    for name, cx, cy in cam_order:
        im = cams.get(name)
        x = cx * 320
        y = top_y + cy * 180
        if im is None:
            draw.rectangle([x, y, x + 319, y + 179], fill=(35, 35, 42))
            continue
        canvas.paste(im, (x, y))
        draw_label(draw, (x + 6, y + 5), name, fonts["small"])
        draw.rectangle([x, y, x + 319, y + 179], outline=(80, 80, 90), width=1)

    # 3D camera-textured FlashOCC occupancy (middle)
    tex640 = crop_resize(Image.fromarray(tex3d), (640, 360))
    canvas.paste(tex640, (970, top_y))
    draw.rectangle([970, top_y, 1609, top_y + 359], outline=(110, 110, 120), width=1)
    draw_label(draw, (978, top_y + 6),
               "FlashOCC 3D occupancy (camera-textured, chase view)", fonts["label"])
    draw_label(draw, (978, top_y + 335),
               "0.4m voxel grid 200x200x16 | dark = untextured / sky-projected", fonts["small"])

    # info panel (right)
    ix0 = 1620
    draw.rectangle([ix0, top_y, W - 1, top_y + 359], fill=(24, 24, 31), outline=(80, 80, 90))
    y = top_y + 8
    tx = ix0 + 10
    lines = [
        ("FlashOCC R50 (6 cameras)", fonts["label"], (240, 240, 245)),
        ("256x704, 18-class Occ3D", fonts["small"], (185, 185, 195)),
        ("offline PyTorch -> C++ map", fonts["small"], (185, 185, 195)),
        (f"scene mIoU: {frame['scene_miou']:.2f}% (local GT)", fonts["small"], (185, 185, 195)),
    ]
    for text, font, color in lines:
        draw.text((tx, y), text, font=font, fill=color)
        y += 21 if font is fonts["label"] else 17
    y += 5
    draw.text((tx, y), "3D colors (FlashOCC palette):", font=fonts["small"], fill=(220, 220, 230))
    y += 19
    legend = [(11, "driveable"), (13, "sidewalk"), (15, "manmade"),
              (16, "vegetation"), (4, "car"), (7, "pedestrian")]
    for k, (cls, name) in enumerate(legend):
        col = k % 2
        row = k // 2
        lx = tx + col * 146
        ly = y + row * 20
        draw.rectangle([lx, ly, lx + 12, ly + 12],
                       fill=tuple(int(v) for v in FLASHOCC_RGB[cls]), outline=(120, 120, 130))
        draw.text((lx + 18, ly - 2), name, font=fonts["small"], fill=(220, 220, 230))
    y += 3 * 20 + 5
    draw.text((tx, y), "Temporal BEV row (pipeline palette):", font=fonts["small"],
              fill=(220, 220, 230))
    y += 18
    draw.text((tx, y), "1,3: SSC-RS   |   2,4: FlashOCC", font=fonts["small"],
              fill=(190, 190, 200))
    y += 17
    draw.text((tx, y), "1,2 semantic  |  3,4 6-cam colored", font=fonts["small"],
              fill=(190, 190, 200))
    y += 17
    draw.text((tx, y), "colored panels show camera RGB where", font=fonts["small"],
              fill=(160, 160, 172))
    y += 16
    draw.text((tx, y), "visible, semantic fallback elsewhere", font=fonts["small"],
              fill=(160, 160, 172))

    # bottom row: 4 cropped temporal BEV panels
    label_y = 404
    bev_y = 430
    panel_w, panel_h = 480, 326
    panels = [
        ("SSC-RS semantic (temporal BEV)", dirs["sscrs_semantic"]),
        ("FlashOCC semantic (temporal BEV)", dirs["flashocc_semantic"]),
        ("SSC-RS + 6-cam color (temporal BEV)", dirs["sscrs_colored"]),
        ("FlashOCC + 6-cam color (temporal BEV)", dirs["flashocc_colored"]),
    ]
    for k, (label, folder) in enumerate(panels):
        x = k * 480
        draw.text((x + 8, label_y), label, font=fonts["label"], fill=(235, 235, 240))
        p = Path(folder) / f"temporal_map_{fid:06d}.png"
        if p.is_file():
            im = Image.open(p).convert("RGB").crop(BEV_CROP_BOX).resize(
                (panel_w, panel_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, bev_y))
        draw.rectangle([x, bev_y, x + panel_w - 1, bev_y + panel_h - 1],
                       outline=(80, 80, 90), width=1)
    return canvas


def compose_3d(frame, tex3d, sem3d, fonts):
    W, H = 1920, 760
    canvas = Image.new("RGB", (W, H), (16, 16, 20))
    draw = ImageDraw.Draw(canvas)
    fid = frame["frame_id"]
    header = (f"FlashOCC 6-camera 3D colored occupancy  |  nuScenes {frame['scene']}  |  "
              f"frame {fid + 1}/{frame['nframes']}  (t={frame['t_sec']:.1f}s)  |  "
              f"camera-textured voxels (0.4m) + novel chase view")
    draw.text((14, 9), header, font=fonts["title"], fill=(242, 242, 246))

    tex = Image.fromarray(tex3d).resize((1280, 720), Image.Resampling.LANCZOS)
    canvas.paste(tex, (0, 40))
    draw.rectangle([0, 40, 1279, 759], outline=(90, 90, 100), width=1)
    draw_label(draw, (12, 48),
               "FlashOCC 3D occupancy: camera-textured voxels (chase view)", fonts["label"])
    draw_label(draw, (12, 732),
               "dark neutral = untextured / sky-projected voxels", fonts["small"])

    cam_path = None
    for cam in frame["frame_spec"]["cameras"]:
        if cam["name"] == "CAM_FRONT":
            cam_path = Path(frame["prepared_dir"]) / cam["image"]
            break
    if cam_path is not None:
        im = Image.open(cam_path).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
        canvas.paste(im, (1280, 40))
    draw.rectangle([1280, 40, 1919, 399], outline=(90, 90, 100), width=1)
    draw_label(draw, (1292, 48), "CAM_FRONT (input)", fonts["label"])

    sem = Image.fromarray(sem3d).resize((640, 360), Image.Resampling.LANCZOS)
    canvas.paste(sem, (1280, 400))
    draw.rectangle([1280, 400, 1919, 759], outline=(90, 90, 100), width=1)
    draw_label(draw, (1292, 408), "FlashOCC 3D semantic (same view)", fonts["label"])
    return canvas


def encode_video(frames_dir, pattern, fps, out_path):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
        "-i", str(Path(frames_dir) / pattern),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="scene-0103")
    parser.add_argument("--flashocc-root", type=Path,
                        default=Path(__file__).resolve().parents[3] / "Occ/FlashOCC")
    parser.add_argument("--prepared-scene", type=Path,
                        default=Path.home() / "dataset/nuscenes/prepared/scene-0103")
    parser.add_argument("--nuscenes-root", type=Path,
                        default=Path.home() / "dataset/nuscenes")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--lidar-translation", nargs=3, default=None)
    parser.add_argument("--sscrs-semantic-dir", type=Path,
                        default=Path("build/out/nuscenes_multicam_semantic"))
    parser.add_argument("--sscrs-colored-dir", type=Path,
                        default=Path("build/out/nuscenes_multicam"))
    parser.add_argument("--flashocc-semantic-dir", type=Path,
                        default=Path("build/out/flashocc_nuscenes_semantic"))
    parser.add_argument("--flashocc-colored-dir", type=Path,
                        default=Path("build/out/flashocc_nuscenes"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("build/out/flashocc_eval"))
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    t_el = load_lidar_translation(args.version, args.nuscenes_root, args.scene,
                                  args.lidar_translation)
    frames = load_scene_frames(args, t_el)
    nframes = len(frames)

    # Local per-frame mIoU on camera-visible GT labels, for context.
    preds_np = np.stack([f["occ"] for f in frames])
    gts = []
    for f in frames:
        npz = np.load(Path(f["info"]["occ_path"]) / "labels.npz")
        gts.append((npz["semantics"], npz["mask_camera"].astype(bool)))
    mious = [frame_miou(preds_np[i], gts[i][0], gts[i][1]) for i in range(nframes)]
    scene_miou = float(np.mean(mious))
    ts0 = frames[0]["timestamp"]
    for i, f in enumerate(frames):
        f["nframes"] = nframes
        f["scene"] = args.scene
        f["prepared_dir"] = str(args.prepared_scene)
        f["t_sec"] = (f["timestamp"] - ts0) * 1e-6
        f["ts0"] = ts0
        f["scene_miou"] = scene_miou
    print(f"scene={args.scene} frames={nframes} lidar_t={t_el.tolist()} "
          f"scene_miou={scene_miou:.2f}%")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames_compare = args.out_dir / "frames_compare"
    frames_3d = args.out_dir / "frames_3d"
    stills = args.out_dir / "stills"
    for d in (frames_compare, frames_3d, stills):
        d.mkdir(parents=True, exist_ok=True)

    print(f"rendering 3D frames with {args.workers} workers...")
    jobs = [(f, str(args.prepared_scene)) for f in frames]
    rendered_3d = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fid, tex, sem in pool.map(_render_3d_job, jobs):
            rendered_3d[fid] = (tex, sem)
            if (fid + 1) % 5 == 0 or fid == nframes - 1:
                print(f"  rendered 3D frame {fid + 1}/{nframes}")

    fonts = {
        "title": load_font(FONT_BOLD, 23),
        "label": load_font(FONT_BOLD, 16),
        "small": load_font(FONT_REGULAR, 13),
    }
    dirs = {
        "sscrs_semantic": args.sscrs_semantic_dir,
        "sscrs_colored": args.sscrs_colored_dir,
        "flashocc_semantic": args.flashocc_semantic_dir,
        "flashocc_colored": args.flashocc_colored_dir,
    }
    for k, v in dirs.items():
        if not Path(v).is_dir():
            print(f"warning: missing {k} directory {v}; panels will be blank")

    for i, f in enumerate(frames):
        fid = f["frame_id"]
        tex, sem = rendered_3d[fid]
        cmp_img = compose_compare(f, tex, mious[i], dirs, fonts)
        cmp_img.save(frames_compare / f"compare_{fid:05d}.png")
        img3d = compose_3d(f, tex, sem, fonts)
        img3d.save(frames_3d / f"frame_{fid:05d}.png")
        if fid == 20:
            cmp_img.save(stills / "compare_frame020.png")
            img3d.save(stills / "3d_frame020.png")
        if (i + 1) % 10 == 0 or i == nframes - 1:
            print(f"  composed frame {i + 1}/{nframes}")

    compare_mp4 = args.out_dir / "flashocc_vs_sscrs_scene0103.mp4"
    encode_video(frames_compare, "compare_%05d.png", args.fps, compare_mp4)
    print(f"encoded {compare_mp4}")
    video_3d = args.out_dir / "flashocc_scene0103_3d_colored.mp4"
    encode_video(frames_3d, "frame_%05d.png", args.fps, video_3d)
    print(f"encoded {video_3d}")

    # contact sheet: comparison + 3D still
    cmp_still = Image.open(stills / "compare_frame020.png").convert("RGB")
    img3d_still = Image.open(stills / "3d_frame020.png").convert("RGB")
    sheet = Image.new("RGB", (1920, 760 + 760 + 12), (10, 10, 14))
    sheet.paste(cmp_still, (0, 0))
    sheet.paste(img3d_still, (0, 760 + 12))
    sheet.save(args.out_dir / "contact_sheet.png")
    print(f"saved {args.out_dir / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
