"""Export nuScenes annotation boxes in the prepared LiDAR frame for offline validation."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from prepare_nuscenes_mini import (
    LIDAR_SENSOR, build_sample_data_map, find_meta_dir, invert_rigid, load_table,
    make_transform, quat_to_rot, sample_chain,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='nuScenes root')
    parser.add_argument('--scene', default='scene-0103')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    meta = find_meta_dir(args.root)

    def index(table):
        return {item['token']: item for item in load_table(meta, table)}

    scene = next(s for s in load_table(meta, 'scene') if s['name'] == args.scene)
    samples = sample_chain(index('sample'), scene)
    sensors = index('calibrated_sensor')
    data = build_sample_data_map(load_table(meta, 'sample_data'), list(sensors.values()),
                                 load_table(meta, 'sensor'))
    poses = index('ego_pose')
    instances = index('instance')
    categories = index('category')
    boxes = defaultdict(list)
    for box in load_table(meta, 'sample_annotation'):
        category = categories[instances[box['instance_token']]['category_token']]['name']
        if category.startswith(('vehicle.', 'human.')):
            boxes[box['sample_token']].append(box)
    ids = {}
    frames = []
    for token in samples:
        scan = data[token][LIDAR_SENSOR]
        pose = poses[scan['ego_pose_token']]
        world = make_transform(pose['rotation'], pose['translation'])
        # prepare_nuscenes_mini rotates the raw scan into ego axes, retaining its origin.
        world[:3, 3] += world[:3, :3] @ sensors[scan['calibrated_sensor_token']]['translation']
        local = invert_rigid(world)
        tracks = []
        for box in boxes[token]:
            tid = ids.setdefault(box['instance_token'], len(ids))
            xyz = local[:3, :3] @ box['translation'] + local[:3, 3]
            rotation = local[:3, :3] @ quat_to_rot(box['rotation'])
            width, length, height = box['size']
            yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
            tracks.append([tid, *xyz, length, width, height, yaw])
        frames.append(tracks)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(frames, allow_nan=False))
    print(f'{args.scene}: {len(frames)} frames, {len(ids)} annotation tracks')


if __name__ == '__main__':
    main()
