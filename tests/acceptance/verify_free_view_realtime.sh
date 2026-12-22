#!/usr/bin/env bash
# Throughput and frame-count check on the 40-frame scene-0103 replay.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../build"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 - "$work" "$@" <<'PY'
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('work', type=Path)
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--online', type=int, choices=[294, 518], help='TensorRT input height')
mode.add_argument('--planning', action='store_true', help='native FlashOCC, tracks, A* and online depth')
mode.add_argument('--raw', action='store_true', help='skip depth caches and annotations')
args = parser.parse_args()
name = 'planning' if args.planning else ('online' if args.online else 'realtime')
group = 'integrated' if args.planning else 'visualization'
config = json.loads(Path(f'../config/{group}/pipeline_gaussian_{name}.json').read_text())
nodes = {n['type']: n['params'] for n in config['nodes']}
mapping = nodes['gaussian_map']
if args.online or args.planning:
    if mapping.get('depth_dir') or mapping.get('surface_dir'):
        raise SystemExit('Online configuration must not use cached depth')
    if args.online == 294:
        mapping['depth_engine'] = mapping['depth_engine'].replace('_518.plan', '_294.plan')
elif args.raw:
    mapping.update(depth_dir='', surface_dir='', tracks_file='')
else:
    for key, ext in [('depth_dir', 'bin'), ('surface_dir', 'png')]:
        for i in range(40):
            path = Path(mapping[key])/f'{i:06d}.{ext}'
            if not path.is_file():
                raise SystemExit(f'Missing {path}. See docs/visualization/free_view.md or run with --raw.')
nodes['free_view_visualizer'].update(view3d_device='cuda', video_path_3d=str(args.work/'replay.mp4'))
(args.work/'config.json').write_text(json.dumps(config))
PY
timeout 60 ./lidar_app --config "$work/config.json" > "$work/log" 2>&1 ||
    { tail -30 "$work/log"; exit 1; }
python3 - "$work" <<'PY'
import json
from pathlib import Path
import re
import subprocess
import sys
from fractions import Fraction

work = Path(sys.argv[1])
log = (work/'log').read_text()
stats = [line for line in log.splitlines() if '[FreeView] maps=' in line]
if not stats or 'Render worker stopped' in log:
    raise SystemExit(log[-2000:])
print(stats[-1])
params = json.loads((work/'config.json').read_text())['nodes']
mapping = next(n['params'] for n in params if n['type'] == 'gaussian_map')
if 'depth_engine' in mapping:
    estimated = re.findall(r'\[DepthTRT\] frame=(\d+) fitted=6 ', log)
    consumed = re.findall(r'\[GaussianMap\] frame=(\d+) cameras=6 raw=\d+ depth=[1-9]\d* ', log)
    if estimated != list(map(str, range(40))) or estimated != consumed:
        raise SystemExit('Depth or map frames missing, out of order, or using LiDAR fallback')
    for metric in ('depth_ms', 'build_ms'):
        times = sorted(map(float, re.findall(rf'\b{metric}=([\d.]+)', log)))
        if len(times) != 40:
            raise SystemExit(f'Missing measurements for {metric}')
        print(f'{metric} mean={sum(times)/len(times):.2f} p95={times[37]:.2f}')
if any(n['type'] == 'astar_planner' for n in params):
    occ = re.findall(r'\[FlashOCC\] frame=(\d+) cameras=6 inference_ms=([\d.]+) total_ms=([\d.]+)', log)
    if [i for i, _, _ in occ] != list(map(str, range(40))):
        raise SystemExit('Missing online FlashOCC outputs or unexpected frame order')
    for idx, label in [(1, 'inference_ms'), (2, 'total_ms')]:
        times = sorted(float(row[idx]) for row in occ)
        print(f'FlashOCC {label} mean={sum(times)/len(times):.2f} p95={times[37]:.2f}')
    overlays = re.findall(r'\[Perception\] frame=(\d+) occ=true path_points=(\d+) moving=(\d+)', log)
    plans = re.findall(r'Generated trajectory: points=(\d+), feasible=(\w+), .*costmap_used=true', log)
    if ([f for f, _, _ in overlays] != list(map(str, range(40))) or len(plans) != 40
            or not any(int(count) for _, _, count in overlays)):
        raise SystemExit('Missing or misaligned occupancy, plans or moving tracks')
    for (frame, shown, _), (points, valid) in zip(overlays, plans):
        if int(shown) != (int(points) if valid == 'true' else 0):
            raise SystemExit(f'Trajectory mismatch on frame {frame}')
    valid = sum(int(shown) > 0 for _, shown, _ in overlays)
    if not 0 < valid < 40:
        raise SystemExit('Expected both valid and blocked paths on scene-0103')
    print(f'Overlays matched planner output on 40 frames, {valid} with a route')
m = dict(re.findall(r'(\w+)=([\d.]+)', stats[-1]))
video = json.loads(subprocess.check_output([
    'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
    '-show_entries', 'stream=nb_read_frames,avg_frame_rate,width,height',
    '-of', 'json', str(work/'replay.mp4')
]))['streams'][0]
if (int(m['maps']) != 40 or int(m['rendered']) != int(video['nb_read_frames'])
        or int(m['interpolated']) == 0 or Fraction(video['avg_frame_rate']) != 30
        or (video['width'], video['height']) != (960, 540)):
    raise SystemExit(f'Invalid replay: {video}')
# Allow 5% scheduling variation. Also require delivered frames, since an MP4
# can report the nominal 30 fps even if the renderer missed its deadlines.
if (float(m['map_hz']) < 9.5 or float(m['render_hz']) < 28.5
        or int(m['rendered']) < 113 or int(m['missed']) > 5):
    raise SystemExit('10/30 Hz replay target missed')
print('PASS: real-time free view')
PY
