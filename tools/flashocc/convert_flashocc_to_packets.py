#!/usr/bin/env python3
"""Convert offline FlashOCC predictions into the pipeline's OccupancyPacket grid.

FlashOCC (6-camera) predicts a 200x200x16 voxel grid at 0.4 m in the nuScenes
ego frame, with 18 classes (0..16 semantics, 17 free).  The C++ pipeline consumes
256x256x32 uint8 grids at 0.2 m in the LiDAR-origin / ego-oriented frame used by
tools/nuscenes/prepare_nuscenes_mini.py.

This script:
  1. matches each prepared scene frame to a FlashOCC prediction by timestamp;
  2. converts ego-frame FlashOCC coordinates to the prepared proc/LiDAR frame
     (p_proc = p_ego - lidar_translation_in_ego);
  3. resamples onto the pipeline occupancy grid and maps FlashOCC semantics to
     the pipeline's 20-class ids (0 = empty/free);
  4. writes one flat uint8 file per frame for OccupancyFileInferNode.

Offline-only tool; not part of the C++ runtime.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

# FlashOCC (18) -> pipeline SemanticKITTI-like (20, 0=empty) class ids.
# 0 others->other-vehicle(5), 1 barrier->fence(14), 2 bicycle->bicycle(2),
# 3 bus->other-vehicle(5), 4 car->car(1), 5 constr->other-vehicle(5),
# 6 motorcycle->motorcycle(3), 7 pedestrian->person(6),
# 8 traffic_cone->traffic-sign(19), 9 trailer->truck(4), 10 truck->truck(4),
# 11 driveable_surface->road(9), 12 other_flat->other-ground(12),
# 13 sidewalk->sidewalk(11), 14 terrain->terrain(17),
# 15 manmade->building(13), 16 vegetation->vegetation(15), 17 free->empty(0)
FLASHOCC_TO_PIPELINE = np.array(
    [5, 14, 2, 5, 1, 5, 3, 6, 19, 4, 4, 9, 12, 11, 17, 13, 15, 0],
    dtype=np.uint8,
)

# Pipeline OccupancyPacket grid constants (mirror packet.h).
PKT_W, PKT_H, PKT_D = 256, 256, 32
PKT_RES = 0.2
PKT_ORIGIN = np.array([0.0, -25.6, -2.0], dtype=np.float64)

# FlashOCC grid constants (flashocc-r50.py grid_config + Dz=16).
FO_W, FO_H, FO_D = 200, 200, 16
FO_RES = 0.4
FO_ORIGIN = np.array([-40.0, -40.0, -1.0], dtype=np.float64)


def load_lidar_translation(args):
    if args.lidar_translation is not None:
        vals = [float(v) for v in args.lidar_translation]
        if len(vals) != 3:
            raise SystemExit("--lidar-translation expects 3 values")
        return np.asarray(vals, dtype=np.float64)
    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError as exc:
        raise SystemExit(
            "nuscenes devkit not available; pass --lidar-translation x y z"
        ) from exc
    nusc = NuScenes(version=args.version, dataroot=str(args.nuscenes_root), verbose=False)
    scene_tok = nusc.field2token("scene", "name", args.scene)[0]
    first = nusc.get("scene", scene_tok)["first_sample_token"]
    sample = nusc.get("sample", first)
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    return np.asarray(cs["translation"], dtype=np.float64)


def build_mapping(t_el):
    """Return packet voxel centers -> FlashOCC class grid indices.

    The mapping is separable per axis, so we precompute per-axis packet slice
    and corresponding FlashOCC index arrays.
    """
    lx = PKT_ORIGIN[0] + (np.arange(PKT_W, dtype=np.float64) + 0.5) * PKT_RES
    ly = PKT_ORIGIN[1] + (np.arange(PKT_H, dtype=np.float64) + 0.5) * PKT_RES
    lz = PKT_ORIGIN[2] + (np.arange(PKT_D, dtype=np.float64) + 0.5) * PKT_RES
    axes = []
    for pkt_coord, shift, origin, size, resolution in (
        (lx, t_el[0], FO_ORIGIN[0], FO_W, FO_RES),
        (ly, t_el[1], FO_ORIGIN[1], FO_H, FO_RES),
        (lz, t_el[2], FO_ORIGIN[2], FO_D, FO_RES),
    ):
        ego_coord = pkt_coord + shift
        idx = np.floor((ego_coord - origin) / resolution).astype(np.int64)
        valid = (idx >= 0) & (idx < size)
        pkt_slice = np.nonzero(valid)[0]
        axes.append((pkt_slice, idx[valid]))
    return axes


def convert_frame(pred, axes):
    out = np.zeros((PKT_W, PKT_H, PKT_D), dtype=np.uint8)
    (px, fx), (py, fy), (pz, fz) = axes
    if len(px) == 0 or len(py) == 0 or len(pz) == 0:
        return out
    gathered = pred[np.ix_(fx, fy, fz)]
    out[np.ix_(px, py, pz)] = FLASHOCC_TO_PIPELINE[gathered]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="scene-0103")
    parser.add_argument("--flashocc-root", type=Path,
                        default=Path("/home/sevnce/project/Occ/FlashOCC"))
    parser.add_argument("--prepared-scene", type=Path,
                        default=Path("/home/sevnce/dataset/nuscenes/prepared/scene-0103"))
    parser.add_argument("--nuscenes-root", type=Path,
                        default=Path("/home/sevnce/dataset/nuscenes"))
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--lidar-translation", nargs=3, default=None,
                        help="LIDAR_TOP translation in ego frame (x y z); "
                             "auto-read from nuScenes tables if omitted")
    parser.add_argument("--out-dir", type=Path,
                        default=Path("build/out/flashocc_packets"))
    args = parser.parse_args()

    data_root = args.flashocc_root / "data" / "occ3d_mini"
    infos = pickle.load(open(data_root / "bevdetv2-nuscenes_infos_mini_all.pkl", "rb"))["infos"]
    preds = pickle.load(open(data_root / "test_results_all.pkl", "rb"))
    if len(infos) != len(preds):
        raise SystemExit(f"infos ({len(infos)}) != preds ({len(preds)})")

    manifest = json.load(open(args.prepared_scene / "cameras.json"))
    frames = manifest["frames"]
    scene_infos = [(i, info, preds[i]) for i, info in enumerate(infos)
                   if info.get("scene_name") == args.scene]
    by_timestamp = {info["timestamp"]: pred for _, info, pred in scene_infos}
    if len(by_timestamp) != len(scene_infos):
        raise SystemExit(f"duplicate timestamps in FlashOCC infos for {args.scene}")

    t_el = load_lidar_translation(args)
    axes = build_mapping(t_el)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    class_hist = np.zeros(20, dtype=np.int64)
    for frame_spec in frames:
        fid = int(frame_spec["frame_id"])
        ts = int(frame_spec["timestamp"])
        if ts not in by_timestamp:
            raise SystemExit(f"no FlashOCC prediction for frame {fid} timestamp {ts}")
        pred = np.asarray(by_timestamp[ts], dtype=np.uint8)
        if pred.shape != (FO_W, FO_H, FO_D):
            raise SystemExit(f"unexpected FlashOCC prediction shape {pred.shape}")
        out = convert_frame(pred, axes)
        out.tofile(args.out_dir / f"{fid:06d}.bin")
        class_hist += np.bincount(out.reshape(-1), minlength=20)

    print(f"scene={args.scene} frames={len(frames)} t_el={t_el.tolist()}")
    print(f"wrote {args.out_dir}/000000.bin .. {args.out_dir}/{len(frames) - 1:06d}.bin")
    counts = {i: int(c) for i, c in enumerate(class_hist) if c > 0}
    print(f"packet total voxels={int(class_hist.sum())} class_counts={counts}")


if __name__ == "__main__":
    main()
