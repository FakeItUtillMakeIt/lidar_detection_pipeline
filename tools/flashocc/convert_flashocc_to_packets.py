#!/usr/bin/env python3
"""Convert offline FlashOCC predictions into native C++ OccupancyPacket grids.

FlashOCC (6-camera) predicts a 200x200x16 voxel grid at 0.4 m in the nuScenes
ego frame, with 18 classes (0..16 semantics, 17 free).  The C++ pipeline stores
the occupancy grid in the LiDAR-origin / ego-oriented ("proc") frame used by
tools/nuscenes/prepare_nuscenes_mini.py.

This script:
  1. matches each prepared scene frame to a FlashOCC prediction by timestamp;
  2. converts ego-frame FlashOCC grid origin to the prepared proc/LiDAR frame
     (origin_proc = origin_ego - lidar_translation_in_ego);
  3. maps FlashOCC semantics to the pipeline's 20-class ids (0 = empty/free);
  4. writes one flat uint8 file per frame plus grid.json for OccupancyFileInferNode.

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
    parser.add_argument("--lidar-translation", nargs=3, default=None,
                        help="LIDAR_TOP translation in ego frame (x y z); "
                             "auto-read from nuScenes tables if omitted")
    parser.add_argument("--out-dir", type=Path,
                        default=Path("build/out/flashocc_packets_native"))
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
    origin = [float(FO_ORIGIN[i] - t_el[i]) for i in range(3)]
    grid = {
        "width": FO_W,
        "height": FO_H,
        "depth": FO_D,
        "voxel_size": float(FO_RES),
        "origin_x": origin[0],
        "origin_y": origin[1],
        "origin_z": origin[2],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "grid.json", "w", encoding="utf-8") as f:
        json.dump(grid, f, indent=2)
        f.write("\n")

    class_hist = np.zeros(20, dtype=np.int64)
    for frame_spec in frames:
        fid = int(frame_spec["frame_id"])
        ts = int(frame_spec["timestamp"])
        if ts not in by_timestamp:
            raise SystemExit(f"no FlashOCC prediction for frame {fid} timestamp {ts}")
        pred = np.asarray(by_timestamp[ts], dtype=np.uint8)
        if pred.shape != (FO_W, FO_H, FO_D):
            raise SystemExit(f"unexpected FlashOCC prediction shape {pred.shape}")
        out = FLASHOCC_TO_PIPELINE[pred]
        out.tofile(args.out_dir / f"{fid:06d}.bin")
        class_hist += np.bincount(out.reshape(-1), minlength=20)

    print(f"scene={args.scene} frames={len(frames)} t_el={t_el.tolist()}")
    print(f"grid={FO_W}x{FO_H}x{FO_D} res={FO_RES} origin={origin}")
    print(f"wrote {args.out_dir}/grid.json and 000000.bin .. {len(frames) - 1:06d}.bin")
    counts = {i: int(c) for i, c in enumerate(class_hist) if c > 0}
    print(f"packet total voxels={int(class_hist.sum())} class_counts={counts}")


if __name__ == "__main__":
    main()
