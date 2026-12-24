#!/usr/bin/env python3
"""Prepare raw nuScenes mini data for the C++ multi-camera color pipeline.

With --camera-only, the left front exposure sets the clock and the vehicle
reference frame. No pointcloud directory or LiDAR calibration is needed.
The default mode retains the LiDAR-aligned layout.
It converts each scene into:
  <out>/<scene>/pointcloud/%06d.bin   float32 N x 4 (x, y, z, intensity)
  <out>/<scene>/images/<CAM>/%06d.<ext> symlink to original image
  <out>/<scene>/poses.csv              frame_id + 12 row-major T_world_lidar values
  <out>/<scene>/cameras.json           per-frame 6-camera 3x4 projection matrices

Coordinate convention:
  - Raw nuScenes LIDAR_TOP points are rotated into an ego-aligned orientation
    (x forward, y left, z up) while keeping the LiDAR sensor origin.
  - World frame is the first LiDAR keyframe processed-frame in the scene.
  - Camera 3x4 projection matrices map points in the current LiDAR frame
    (the converted pointcloud frame) to image pixel homogeneous coordinates.
"""

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np

CAMERA_ORDER = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]
LIDAR_SENSOR = "LIDAR_TOP"


def load_table(meta_dir: Path, name: str):
    path = meta_dir / f"{name}.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def quat_to_rot(q):
    """nuScenes quaternion order is [w, x, y, z]."""
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n <= 0:
        raise ValueError("invalid zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def make_transform(rotation_quat, translation):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rot(rotation_quat)
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def invert_rigid(T):
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ t
    return inv


def find_meta_dir(root: Path) -> Path:
    candidate = root / "v1.0-mini"
    if (candidate / "sample.json").is_file():
        return candidate
    if (root / "sample.json").is_file():
        return root
    raise FileNotFoundError(
        f"Cannot find v1.0-mini metadata (sample.json) under {root}"
    )


def sample_chain(samples_by_token, scene):
    tokens = []
    tok = scene.get("first_sample_token", "")
    seen = set()
    while tok:
        if tok in seen:
            raise RuntimeError("cycle in sample chain")
        seen.add(tok)
        sample = samples_by_token[tok]
        tokens.append(tok)
        tok = sample.get("next", "")
    if not tokens:
        raise RuntimeError(f"scene {scene.get('name')} has no samples")
    return tokens


def build_sample_data_map(sample_datas, calibrated_sensors, sensors):
    sensor_by_token = {s["token"]: s for s in sensors}
    cs_by_token = {cs["token"]: cs for cs in calibrated_sensors}
    channel_by_cs = {}
    for cs in calibrated_sensors:
        sensor = sensor_by_token[cs["sensor_token"]]
        channel_by_cs[cs["token"]] = sensor["channel"]
    result = {}
    for sd in sample_datas:
        # Sweeps share a sample_token with a keyframe. Do not allow table
        # iteration order to replace the synchronized sample with a sweep.
        if not sd["is_key_frame"]:
            continue
        sample_token = sd.get("sample_token", "")
        if not sample_token:
            continue
        channel = channel_by_cs[sd["calibrated_sensor_token"]]
        result.setdefault(sample_token, {})[channel] = sd
    return result


def process_scene(
    root: Path,
    out_root: Path,
    scene: dict,
    samples,
    sample_datas_by_sample,
    calibrated_sensors,
    ego_poses,
    camera_only=False,
):
    samples_by_token = {s["token"]: s for s in samples}
    cs_by_token = {cs["token"]: cs for cs in calibrated_sensors}
    ep_by_token = {ep["token"]: ep for ep in ego_poses}

    scene_name = scene["name"]
    sample_tokens = sample_chain(samples_by_token, scene)
    scene_out = out_root / scene_name
    if scene_out.exists():
        shutil.rmtree(scene_out)
    if not camera_only:
        (scene_out / "pointcloud").mkdir(parents=True, exist_ok=True)
    for cam in CAMERA_ORDER:
        (scene_out / "images" / cam).mkdir(parents=True, exist_ok=True)

    frames = []
    pose_rows = []
    T_global_proc0_inv = None
    total_points = 0

    for frame_idx, sample_token in enumerate(sample_tokens):
        sample = samples_by_token[sample_token]
        data = sample_datas_by_sample.get(sample_token, {})
        # FlashOCC uses the left front exposure as its reference time.
        key_sd = data.get("CAM_FRONT_LEFT")
        key_from_global = None
        if key_sd:
            key_pose = ep_by_token[key_sd["ego_pose_token"]]
            global_from_key = make_transform(key_pose["rotation"], key_pose["translation"])
            key_from_global = invert_rigid(global_from_key)
        if camera_only:
            if not key_sd or any(cam not in data for cam in CAMERA_ORDER):
                raise RuntimeError(f"incomplete camera rig on frame {frame_idx}")
            # Virtual vehicle centre in ego axes. No LiDAR calibration or files.
            translation = np.array([1.0, 0.0, 1.84])
            global_from_ego = global_from_key
            timestamp = int(key_sd["timestamp"])
        else:
            if LIDAR_SENSOR not in data:
                raise RuntimeError(f"scene {scene_name} frame {frame_idx} missing {LIDAR_SENSOR}")
            lidar_sd = data[LIDAR_SENSOR]
            lidar_cs = cs_by_token[lidar_sd["calibrated_sensor_token"]]
            R_el = quat_to_rot(lidar_cs["rotation"])
            translation = np.asarray(lidar_cs["translation"], dtype=np.float64)

            raw_lidar_path = root / lidar_sd["filename"]
            if not raw_lidar_path.is_file():
                raise FileNotFoundError(f"missing LiDAR file: {raw_lidar_path}")
            raw = np.fromfile(str(raw_lidar_path), dtype=np.float32)
            if raw.size % 5 != 0:
                raise RuntimeError(
                    f"unexpected LiDAR point record size in {raw_lidar_path}: {raw.size}"
                )
            pts = raw.reshape(-1, 5)
            xyz = pts[:, :3].astype(np.float64)
            proc_xyz = (R_el @ xyz.T).T.astype(np.float32)
            out_pts = np.empty((pts.shape[0], 4), dtype=np.float32)
            out_pts[:, :3] = proc_xyz
            out_pts[:, 3] = pts[:, 3]
            pc_name = f"{frame_idx:06d}.bin"
            out_pts.tofile(str(scene_out / "pointcloud" / pc_name))
            total_points += pts.shape[0]

            lidar_ep = ep_by_token[lidar_sd["ego_pose_token"]]
            global_from_ego = make_transform(
                lidar_ep["rotation"], lidar_ep["translation"]
            )
            timestamp = int(sample.get("timestamp", 0))

        T_ego_proc = np.eye(4, dtype=np.float64)
        T_ego_proc[:3, 3] = translation
        T_global_proc = global_from_ego @ T_ego_proc
        if T_global_proc0_inv is None:
            T_global_proc0_inv = invert_rigid(T_global_proc)
        T_world_proc = T_global_proc0_inv @ T_global_proc
        pose_3x4 = T_world_proc[:3, :]
        pose_rows.append(
            [frame_idx] + [float(v) for v in pose_3x4.reshape(-1)]
        )

        cameras = []
        for cam in CAMERA_ORDER:
            if cam not in data:
                continue
            cam_sd = data[cam]
            cam_cs = cs_by_token[cam_sd["calibrated_sensor_token"]]
            T_ego_cam = make_transform(cam_cs["rotation"], cam_cs["translation"])
            intrinsic = np.asarray(cam_cs["camera_intrinsic"], dtype=np.float64)
            if intrinsic.shape != (3, 3):
                raise RuntimeError(f"bad intrinsic for {cam} frame {frame_idx}")
            cam_ep = ep_by_token[cam_sd["ego_pose_token"]]
            T_global_ego_cam = make_transform(cam_ep["rotation"], cam_ep["translation"])
            T_cam_proc = (
                invert_rigid(T_ego_cam)
                @ invert_rigid(T_global_ego_cam)
                @ T_global_proc
            )
            P = intrinsic @ T_cam_proc[:3, :]
            if not np.all(np.isfinite(P)):
                raise RuntimeError(f"non-finite projection for {cam} frame {frame_idx}")
            src_img = root / cam_sd["filename"]
            if not src_img.is_file():
                raise FileNotFoundError(f"missing camera image: {src_img}")
            ext = src_img.suffix or ".jpg"
            rel_img = Path("images") / cam / f"{frame_idx:06d}{ext}"
            dst_img = scene_out / rel_img
            os.symlink(str(src_img), str(dst_img))
            cameras.append(
                {
                    "name": cam,
                    "timestamp": int(cam_sd["timestamp"]),
                    "image": str(rel_img),
                    "projection": [float(v) for v in P.reshape(-1)],
                }
            )
            if not camera_only:
                # Compensate ego motion between each exposure and the LiDAR sweep.
                lidar_ego_from_cam = invert_rigid(global_from_ego) @ T_global_ego_cam @ T_ego_cam
                rays = lidar_ego_from_cam[:3].copy()
                rays[:, :3] = rays[:, :3] @ np.linalg.inv(intrinsic)
                cameras[-1]["pixel_depth_to_lidar_ego"] = rays.flatten().tolist()
            if key_from_global is not None:
                key_from_cam = key_from_global @ T_global_ego_cam @ T_ego_cam
                # Multiply [u*depth, v*depth, depth, 1] by this 3x4 matrix.
                rays = key_from_cam[:3].copy()
                rays[:, :3] = rays[:, :3] @ np.linalg.inv(intrinsic)
                cameras[-1]["pixel_depth_to_key_ego"] = rays.flatten().tolist()
        if not cameras:
            raise RuntimeError(f"scene {scene_name} frame {frame_idx} has no cameras")
        translation_key = "reference_translation" if camera_only else "lidar_translation"
        frames.append(
            {
                "frame_id": frame_idx,
                "timestamp": timestamp,
                translation_key: translation.tolist(),
                "cameras": cameras,
            }
        )

        if not camera_only:
            frames[-1]["lidar_timestamp"] = int(lidar_sd["timestamp"])

    with open(scene_out / "poses.csv", "w", encoding="utf-8") as f:
        f.write("# frame_id m00 m01 m02 m03 m10 m11 m12 m13 m20 m21 m22 m23\n")
        for row in pose_rows:
            f.write(" ".join([str(int(row[0]))] + [f"{v:.9f}" for v in row[1:]]) + "\n")

    manifest = {
        "scene": scene_name,
        "num_frames": len(frames),
        "camera_order": CAMERA_ORDER,
        "frames": frames,
    }
    with open(scene_out / "cameras.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(
        f"[prepare_nuscenes_mini] {scene_name}: frames={len(frames)} "
        f"points={total_points} cameras={len(CAMERA_ORDER)} -> {scene_out}",
        flush=True,
    )
    return {
        "scene": scene_name,
        "num_frames": len(frames),
        "output_dir": str(scene_out),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Prepare raw nuScenes mini for the multi-camera color pipeline"
    )
    parser.add_argument(
        "--nuscenes-root",
        default=str(Path.home() / "dataset/nuscenes"),
        help="Extracted nuScenes mini root (containing v1.0-mini/ and samples/)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Prepared output root directory",
    )
    parser.add_argument(
        "--scene",
        action="append",
        default=None,
        help="Scene name(s) to process, e.g. scene-0103; default: all scenes",
    )
    parser.add_argument(
        "--list-scenes",
        action="store_true",
        help="List scenes and exit",
    )
    parser.add_argument("--camera-only", action="store_true",
                        help="Prepare six-camera keyframes without LiDAR files or calibration")
    args = parser.parse_args()

    root = Path(args.nuscenes_root).resolve()
    default_out = Path("data/replay/vision") if args.camera_only else Path.home() / "dataset/nuscenes/prepared"
    out_root = Path(args.output_dir or default_out).resolve()
    meta_dir = find_meta_dir(root)
    scenes = load_table(meta_dir, "scene")
    samples = load_table(meta_dir, "sample")
    sample_datas = load_table(meta_dir, "sample_data")
    calibrated_sensors = load_table(meta_dir, "calibrated_sensor")
    ego_poses = load_table(meta_dir, "ego_pose")
    sensors = load_table(meta_dir, "sensor")
    sample_datas_by_sample = build_sample_data_map(
        sample_datas, calibrated_sensors, sensors
    )
    print(
        f"[prepare_nuscenes_mini] root={root} meta={meta_dir} "
        f"scenes={len(scenes)} samples={len(samples)} sample_data={len(sample_datas)}",
        flush=True,
    )
    scenes = sorted(scenes, key=lambda s: s["name"])
    if args.list_scenes:
        for s in scenes:
            print(s["name"])
        return 0
    selected = scenes
    if args.scene:
        wanted = set(args.scene)
        selected = [s for s in scenes if s["name"] in wanted]
        missing = wanted - {s["name"] for s in selected}
        if missing:
            raise SystemExit(f"unknown scenes: {sorted(missing)}")

    out_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for scene in selected:
        summary.append(
            process_scene(
                root,
                out_root,
                scene,
                samples,
                sample_datas_by_sample,
                calibrated_sensors,
                ego_poses,
                camera_only=args.camera_only,
            )
        )
    with open(out_root / "scenes.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[prepare_nuscenes_mini] prepared {len(summary)} scene(s) in {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
