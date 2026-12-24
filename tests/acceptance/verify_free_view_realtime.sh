#!/usr/bin/env bash
# Throughput and frame-count check on the 40-frame scene-0103 replay.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../build"
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
work="$root/build"
mkdir "$work"
python3 - "$work" "$@" <<'PY'
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('work', type=Path)
parser.add_argument('--delay-ms', type=int, help='override render delay for this replay only')
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--online', type=int, choices=[294, 518], help='TensorRT input height')
mode.add_argument('--planning', action='store_true', help='native FlashOCC, tracks, A* and online depth')
mode.add_argument('--vision', action='store_true', help='six cameras only, no LiDAR or tracks')
mode.add_argument('--detection', choices=['fast', 'full'], help='dynamic planning with PointPillars')
mode.add_argument('--local-map', nargs='?', choices=['full','fast'], const='full', help='rolling static occupancy and Gaussian inset')
mode.add_argument('--global-map', action='store_true', help='persist static tiles in a temporary database')
photo = parser.add_mutually_exclusive_group()
photo.add_argument('--photo-off', action='store_true', help='disable photometric optimization with --global-map')
photo.add_argument('--photo-cpu', action='store_true', help='use CPU photometric gradients with --global-map')
parser.add_argument('--loops', type=int, choices=[1, 10], default=1, help='repeat local mapping in one process')
mode.add_argument('--dynamic', action='store_true', help='space-time planning and forecasts')
mode.add_argument('--fusion', choices=['raw', 'sscrs'], help='FlashOCC with LiDAR evidence and optional SSC-RS')
mode.add_argument('--raw', action='store_true', help='skip depth caches and annotations')
args = parser.parse_args()
name = 'planning' if args.planning else ('online' if args.online else 'realtime')
group = 'integrated' if args.planning else 'visualization'
path = Path(f'../config/{group}/pipeline_gaussian_{name}.json')
if args.fusion:
    suffix = 'sscrs_' if args.fusion == 'sscrs' else ''
    path = Path(f'../config/integrated/pipeline_fusion_{suffix}gaussian_planning.json')
    (args.work / 'fusion').touch()
if args.dynamic or args.detection:
    preset = {None: 'planning', 'fast': 'detection_fast', 'full': 'detection'}[args.detection]
    path = Path(f'../config/integrated/pipeline_dynamic_{preset}.json')
    (args.work / 'fusion').touch()
if args.global_map:
    path = Path('../config/mapping/pipeline_global_mapping.json')
    (args.work / 'fusion').touch()
elif args.local_map:
    suffix = '_fast' if args.local_map == 'fast' else ''
    path = Path(f'../config/mapping/pipeline_local_mapping{suffix}.json')
    (args.work / 'fusion').touch()
elif args.loops != 1:
    parser.error('--loops requires --local-map or --global-map')
if args.vision:
    path = Path('../config/integrated/pipeline_vision_gaussian_planning.json')
    # Isolated working directory with no point clouds, annotations or cached predictions.
    for source in map(Path, [
            '../model/flashocc/camera.plan', '../model/flashocc/occupancy.plan',
            '../model/depth_anything_v2/depth_v2_small_294.plan',
            '../data/replay/vision/scene-0103/cameras.json', '../data/replay/vision/scene-0103/images',
            '../data/replay/vision/scene-0103/poses.csv']):
        dest = args.work / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(source.resolve(strict=True))
config = json.loads(path.read_text())
nodes = {n['type']: n['params'] for n in config['nodes']}
if args.photo_cpu or args.photo_off:
    if not args.global_map:
        parser.error('--photo-cpu and --photo-off require --global-map')
    nodes['temporal_occupancy_map']['photometric_cuda'] = False
    if args.photo_off:
        nodes['temporal_occupancy_map'].update(photometric_fit=False, photometric_keyframes=0)
        nodes['gaussian_map'].update(dense_splat_budget=0, dense_keyframes=0)
if args.global_map:
    nodes['temporal_occupancy_map']['global_map_path'] = str(args.work/'map.sqlite3')
if args.loops > 1:
    # Reuse the actual camera and LiDAR files. The pose jumps at scene
    # boundaries are for load testing only, not trajectory evaluation.
    import copy
    source = Path('../data/replay/fusion/scene-0103').resolve()
    replay = args.work / 'repeat'
    (replay/'pointcloud').mkdir(parents=True)
    (replay/'images').symlink_to(source/'images')
    manifest = json.loads((source/'cameras.json').read_text())
    poses = (source/'poses.csv').read_text().splitlines()
    frames, lines = [], [poses[0]]
    for loop in range(args.loops):
        for original in manifest['frames']:
            frame = copy.deepcopy(original)
            i, j = frame['frame_id'], len(frames)
            (replay/'pointcloud'/f'{j:06}.bin').symlink_to(source/'pointcloud'/f'{i:06}.bin')
            lines.append(f"{j} {poses[i+1].split(maxsplit=1)[1]}")
            frame['frame_id'] = j
            for key in ('timestamp','lidar_timestamp'):
                frame[key] += loop*20_000_000
            for camera in frame['cameras']:
                camera['timestamp'] += loop*20_000_000
            frames.append(frame)
    manifest.update(frames=frames,num_frames=len(frames))
    (replay/'cameras.json').write_text(json.dumps(manifest))
    (replay/'poses.csv').write_text('\n'.join(lines)+'\n')
    for params in nodes.values():
        for key,value in params.items():
            if isinstance(value,str) and value.startswith('../data/replay/fusion/scene-0103/'):
                params[key] = str(replay / Path(value).name)
mapping = nodes['gaussian_map']
if args.vision or args.fusion:
    kinds = {n['id']: n['type'] for n in config['nodes']}
    edges = [(kinds[e['from']], kinds[e['to']]) for e in config['edges']]
    expected = 'occupancy_fusion' if args.fusion else 'flashocc_trt_infer'
    if (('occupancy_instance_extractor', 'occupancy_instance_tracker') not in edges or
            (expected, 'occupancy_instance_extractor') not in edges or
            ('pose_estimator', 'occupancy_instance_tracker') not in edges or
            [b for a,b in edges if a == 'occupancy_instance_tracker'] != ['free_view_visualizer'] or
            [a for a,b in edges if b == 'astar_planner'] != ['occupancy_costmap'] or
            not nodes['astar_planner'].get('costmap_only') or mapping.get('use_tracks') or
            mapping.get('tracks_file') or 'track_replay' in nodes or 'detection_infer' in nodes):
        raise SystemExit('Instance tracks should only feed the free-view overlay')
if args.online or args.planning or args.vision or args.fusion or args.dynamic or args.detection or args.local_map or args.global_map:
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
if args.delay_ms is not None:
    nodes['free_view_visualizer']['view3d_delay_ms'] = args.delay_ms
nodes['free_view_visualizer'].update(view3d_device='cuda', video_path_3d=str(args.work/'replay.mp4'))
(args.work/'config.json').write_text(json.dumps(config))
PY
if [[ -d "$work/../data/replay/vision" ]]; then
    app="$PWD/lidar_app"
    headless="$PWD/../config/planning/pipeline_vision_planning.json"
    cd "$work"
    timeout 60 "$app" --config "$headless" > "$work/headless.log" 2>&1 ||
        { tail -30 "$work/headless.log"; exit 1; }
    [[ $(grep -c 'Generated trajectory: .*costmap_used=true' "$work/headless.log") -eq 40 ]]
    command=("$app" --async)
elif [[ -f "$work/fusion" ]]; then
    command=(./lidar_app --async)
else
    command=(./lidar_app)
fi
timeout 90 "${command[@]}" --config "$work/config.json" > "$work/log" 2>&1 ||
    { tail -30 "$work/log"; exit 1; }
python3 - "$work" <<'PY'
import json
from pathlib import Path
import re
import subprocess
import sys
from fractions import Fraction

work = Path(sys.argv[1])
loops = 10 if (work/'repeat').exists() else 1
count = 40 * loops
p95 = 38 * loops - 1
log = (work/'log').read_text()
stats = [line for line in log.splitlines() if '[FreeView] maps=' in line]
if not stats or 'Render worker stopped' in log:
    raise SystemExit(log[-2000:])
print(stats[-1])
rows = re.findall(r'\[ReplayLatency\] frame=(\d+) upstream_ms=([\d.]+) map_ms=([\d.]+) '
                  r'queue_ms=([\d.]+) render_ms=([\d.]+) total_ms=([\d.]+)', log)
if rows:
    from math import ceil
    for row in rows:
        upstream, build, queue, render, total = map(float, row[1:])
        if abs(upstream + build + queue + render - total) > .03:
            raise SystemExit('Inconsistent replay timing')
    for name, samples in zip(('upstream', 'map', 'queue', 'render', 'total'), list(zip(*rows))[1:]):
        values = sorted(map(float, samples))
        print(f'Latency {name}_ms n={len(values)} mean={sum(values)/len(values):.2f} '
              f'p95={values[ceil(.95*len(values))-1]:.2f} max={values[-1]:.2f}')
params = json.loads((work/'config.json').read_text())['nodes']
if any(n['params'].get('view3d_local_map') for n in params if n['type']=='free_view_visualizer'):
    updates = re.findall(r'\[TemporalOccupancyMapNode\] frame_id=(\d+) .*?retained_occupied=(\d+) '
                         r'recenter_count=(\d+) .*?update_ms=([\d.]+)', log)
    paired = re.findall(r'\[LocalMap\] paired frame=(\d+)', log)
    if ([int(x[0]) for x in updates] != list(range(count)) or paired != [x[0] for x in updates]
            or int(updates[-1][2]) == 0 or not any(int(x[1]) for x in updates)):
        raise SystemExit('Missing rolling updates, history, recentering or synchronized display')
    elapsed = sorted(float(x[3]) for x in updates)
    print(f'Local map paired={count} recentered={updates[-1][2]} '
          f'update_ms mean={sum(elapsed)/count:.2f} p95={elapsed[p95]:.2f}')
if (work/'map.sqlite3').exists() or any('global_map_path' in n['params'] for n in params):
    import sqlite3
    with sqlite3.connect(work/'map.sqlite3') as db:
        poses = db.execute('SELECT count(*) FROM poses').fetchone()[0]
        tiles = db.execute('SELECT count(*) FROM tiles').fetchone()[0]
        cfg = next(n['params'] for n in params if n['type'] == 'temporal_occupancy_map')
        if cfg.get('online_rgb'):
            rgb = db.execute('SELECT count(*) FROM rgb_tiles').fetchone()[0]
            surfaces = re.findall(r'\[SurfaceRGB\] frame=(\d+) colored=(\d+) tiles=(\d+) splats=(\d+)', log)
            if not rgb or [int(r[0]) for r in surfaces] != list(range(count)) or not all(
                    int(c) and int(t) and 0 < int(n) <= cfg['surface_budget'] for _, c, t, n in surfaces):
                raise SystemExit('Incomplete color fusion or invalid measured splat budget')
            print(f'RGB tiles={rgb} max measured splats={max(int(r[3]) for r in surfaces)}')
            if cfg.get('optimize_splats'):
                fitted = re.findall(r'\[SplatFit\] frame=(\d+) points=(\d+) coarse=\d+ unresolved=(\d+) '
                                    r'radius=([\d.]+) opacity=([\d.]+)', log)
                splits = [0]*count
                if cfg.get('photometric_fit'):
                    tile_stats = re.findall(r'\[PhotoMap\] scan=\d+ applied=\d+ opacity=(\d+) shape=(\d+) '
                                       r'split=(\d+) pruned=(\d+) tiles=(\d+) total=(\d+)',log)
                    if (len(tile_stats)!=count or any(not any(int(row[i]) for row in tile_stats) for i in range(4))
                            or any(int(r[4])>512 or int(r[5])!=int(s[3]) or int(r[2])>cfg['surface_budget']//20
                                   for r,s in zip(tile_stats,surfaces))):
                        raise SystemExit('Invalid photometric tile, gradient or split budget')
                    splits = [int(r[2]) for r in tile_stats]
                    print(f'Mean split={sum(splits)/count:.1f} peak tiles={max(int(r[4]) for r in tile_stats)}')
                if ([int(r[0]) for r in fitted] != list(range(count)) or
                        not all(int(n)+extra == int(s[3]) and 0 <= int(weak) <= int(n)
                                and 0 < float(radius) < .2 and 0 < float(alpha) <= 1
                                for (_,n,weak,radius,alpha),s,extra in zip(fitted,surfaces,splits)) or
                        not any(int(r[2]) < int(r[1]) for r in fitted)):
                    raise SystemExit('Missing or invalid fitted Gaussian parameters')
                print(f'Fitted Gaussian maps={len(fitted)}')
            dense = next(n['params'] for n in params if n['type']=='gaussian_map')
            if dense.get('dense_splat_budget'):
                seeds = re.findall(r'\[DenseGS\] frame=(\d+) points=(\d+) repeated=(\d+) '
                                   r'directional=(\d+) ms=([\d.]+)', log)
                if ([int(s[0]) for s in seeds] != list(range(count))
                        or not all(0 <= int(s[3]) <= int(s[2]) <= int(s[1]) <= dense['dense_splat_budget']
                                   for s in seeds) or not any(int(s[1]) for s in seeds)
                        or (dense.get('dense_keyframes',0)>=2 and not any(int(s[3]) for s in seeds))):
                    raise SystemExit('Missing dense samples or invalid temporal support')
                print(f'Dense mean={sum(int(s[1]) for s in seeds)/count:.1f} '
                      f'directional={sum(int(s[3]) for s in seeds)/count:.1f} '
                      f'ms={sum(float(s[4]) for s in seeds)/count:.2f}')
            if cfg.get('photometric_fit'):
                history = [int(n) for n in re.findall(r'\[PhotoFit\].*?historical_views=(\d+)',log)]
                if not history or max(history) != cfg.get('photometric_keyframes',0):
                    raise SystemExit('Invalid photometric keyframe window')
                fits = re.findall(r'\[PhotoFit\] scan=(\d+) views=(\d+) train=(\d+) held=(\d+) '
                                  r'before=([\d.]+) after=([\d.]+) corrected=(\d+) baseline=([\d.]+)', log)
                timings = re.findall(r'\[PhotoFit\] scan=.*?backend=(\w+) fit_ms=([\d.]+)',log)
                backend = 'cuda' if cfg.get('photometric_cuda') else 'cpu'
                if len(timings) != len(fits) or any(b != backend for b,_ in timings):
                    raise SystemExit(f'Expected {backend} photometric gradients on every fit')
                applied = list(map(int, re.findall(r'\[PhotoMap\] scan=\d+ applied=(\d+)', log)))
                held = sum(int(f[3]) for f in fits)
                if (not held or not any(int(f[1]) == 6+max(history) and int(f[2]) and int(f[6]) for f in fits)
                        or len(applied) != count or any(applied[:2]) or not sum(applied)):
                    raise SystemExit('Missing multi-view fit, invalid warmup or no applied RGB corrections')
                baseline, before, after = (sum(int(f[3])*float(f[i]) for f in fits)/held for i in (7,4,5))
                print(f'Photo fits={len(fits)} held={held} baseline={baseline:.4f} MAE={before:.4f}->{after:.4f} '
                      f'mean applied={sum(applied)/count:.1f} backend={backend} '
                      f'fit_ms={sum(float(ms) for _,ms in timings)/len(timings):.2f}')
            if cfg.get('texture_keyframes'):
                texture_rows = db.execute('SELECT COUNT(*),COUNT(DISTINCT stamp_ns),MAX(length(samples)) '
                                  'FROM texture_views GROUP BY x,y,z').fetchall()
                hits = re.findall(r'\[TextureView\] selected=\d+ seeds=(\d+) holes=(\d+)', log)
                if not texture_rows or any(n != unique or n > cfg['texture_keyframes'] or size > 16384
                                   for n, unique, size in texture_rows):
                    raise SystemExit('Invalid texture history')
                if not any(int(x) for x, _ in hits) or any(int(x) > int(y) for x, y in hits):
                    raise SystemExit('Missing or invalid historical texture projections')
                print(f'Texture tiles={len(texture_rows)} mean direct hits={sum(int(x) for x,_ in hits)/len(hits):.1f}')
    restored = re.findall(r'\[GlobalMap\] frame=\d+ restored=([1-9]\d*)', log)
    if poses != count or not tiles or (count > 40 and not restored):
        raise SystemExit('Incomplete global map or missing tile reloads')
    print(f'Global map poses={poses} tiles={tiles} reloads={len(restored)}')
if any(n['type'] == 'detection_infer' for n in params):
    plans_ms = re.findall(r'\[PlanningLatency\] frame=(\d+) upstream_ms=([\d.]+) plan_ms=([\d.]+) '
                          r'total_ms=([\d.]+)', log)
    if [int(row[0]) for row in plans_ms] != list(range(count)):
        raise SystemExit('Expected dispatch-to-plan timing for all frames')
    if any(abs(float(a)+float(b)-float(t)) > .02 for _,a,b,t in plans_ms):
        raise SystemExit('Inconsistent planning latency')
    totals = sorted(float(t) for _,_,_,t in plans_ms)
    print(f'Dispatch to plan ms mean={sum(totals)/count:.2f} p95={totals[p95]:.2f} '
          f'max={totals[-1]:.2f} over_100ms={sum(t > 100 for t in totals)}')
    if [int(row[0]) for row in rows] != list(range(count)):
        raise SystemExit('Expected first rendered output for each of the detection snapshots')
mapping = next(n['params'] for n in params if n['type'] == 'gaussian_map')
if mapping.get('vehicle_texture_frames'):
    history = re.findall(r'\[VehicleTexture\] frame=(\d+) reused=(\d+)', log)
    pixels = list(map(int, re.findall(r'\[VehicleView\] painted=(\d+)', log)))
    if ([int(x) for x,_ in history] != list(range(count)) or int(history[0][1]) or
            not any(int(n) for _,n in history) or not any(pixels)):
        raise SystemExit('Missing or invalid tracked vehicle texture observations')
    print(f'Vehicle texture history on {sum(int(n)>0 for _,n in history)} maps, '
          f'{sum(pixels)} hole pixels blended across the replay')
if mapping.get('surface_constraints'):
    fits = re.findall(r'\[SurfaceFit\] frame=(\d+) vehicle=(\d+) wall=(\d+)', log)
    if [int(row[0]) for row in fits] != list(range(count)) or not all(
            any(int(row[i]) for row in fits) for i in (1, 2)):
        raise SystemExit('Missing vehicle or facade corrections')
    print(f'Surface fit frames with vehicle support={sum(int(row[1]) > 0 for row in fits)} '
          f'wall support={sum(int(row[2]) > 0 for row in fits)}')
if 'depth_engine' in mapping:
    estimated = re.findall(r'\[DepthTRT\] frame=(\d+) fitted=6 ', log)
    consumed = re.findall(r'\[GaussianMap\] frame=(\d+) cameras=6 raw=\d+ depth=[1-9]\d* ', log)
    if estimated != list(map(str, range(count))) or estimated != consumed:
        raise SystemExit('Depth or map frames missing, out of order, or using geometry fallback')
    for metric in ('depth_ms', 'build_ms'):
        times = sorted(map(float, re.findall(rf'\b{metric}=([\d.]+)', log)))
        if len(times) != count:
            raise SystemExit(f'Missing measurements for {metric}')
        print(f'{metric} mean={sum(times)/len(times):.2f} p95={times[p95]:.2f}')
dynamic = any(n['type'] == 'spacetime_planner' for n in params)
if dynamic or any(n['type'] == 'astar_planner' for n in params):
    occ = re.findall(r'\[FlashOCC\] frame=(\d+) cameras=6 inference_ms=([\d.]+) total_ms=([\d.]+)', log)
    if [i for i, _, _ in occ] != list(map(str, range(count))):
        raise SystemExit('Missing online FlashOCC outputs or unexpected frame order')
    for idx, label in [(1, 'inference_ms'), (2, 'total_ms')]:
        times = sorted(float(row[idx]) for row in occ)
        print(f'FlashOCC {label} mean={sum(times)/len(times):.2f} p95={times[p95]:.2f}')
    vision = (work/'headless.log').exists()
    if vision:
        anchors = re.findall(r'\[GaussianMap\] frame=(\d+) occupancy_anchors=[1-9]\d*', log)
        if anchors != list(map(str, range(count))) or '[CameraSource] frames=40 views=6' not in log:
            raise SystemExit('Missing camera frames or predicted occupancy geometry')
        print('Vision headless and Gaussian planning ran without LiDAR or annotation inputs')
    fusion = next((n['params'] for n in params if n['type'] == 'occupancy_fusion'), None)
    if fusion is not None:
        rows = re.findall(r'\[Fusion\] frame=(\d+) hits=(\d+) added=(\d+) cleared=(\d+) '
                          r'ssc_labels=(\d+) ssc_added=(\d+) fusion_ms=([\d.]+)', log)
        if [int(row[0]) for row in rows] != list(range(count)):
            raise SystemExit('Expected one fusion result per frame')
        means = [sum(map(float, values))/count for values in list(zip(*rows))[1:]]
        if min(means[:3]) <= 0 or any((v > 0) != fusion['require_sscrs'] for v in means[3:5]):
            raise SystemExit(f'Unexpected fusion evidence {means}')
        print('Mean hits=%.1f added=%.1f cleared=%.1f ssc_labels=%.1f ssc_added=%.1f fusion_ms=%.2f' % tuple(means))
    overlays = re.findall(r'\[Perception\] frame=(\d+) occ=true path_points=(\d+) moving=(\d+)', log)
    plans = re.findall(r'Generated trajectory: points=(\d+), feasible=(\w+), .*costmap_used=true', log)
    if dynamic:
        expected = list(map(str, range(count)))
        preds = re.findall(r'\[Prediction\] frame=(\d+) moving=(\d+)', log)
        forecasts = re.findall(r'\[Perception\] frame=(\d+) .* forecasts=(\d+)', log)
        static = re.findall(r'\[StaticOccupancy\] frame=(\d+) dynamic_voxels=(\d+) retained=(\d+)', log)
        profiles = re.findall(r'\[SpaceTime\] frame=(\d+) status=(.*?) points=(\d+)', log)
        if (any([v[0] for v in series] != expected for series in (preds, static, profiles))
                or preds != forecasts or not any(int(v[1]) for v in preds)
                or not any(int(v[1]) and int(v[2]) for v in static)):
            raise SystemExit('Missing or mismatched predictions, static layer, or profiles')
        plans = [(count, 'false' if status == 'No feasible profile' else 'true')
                 for _,status,count in profiles]
        if any(int(count) != (16 if valid == 'true' else 0) for count,valid in plans):
            raise SystemExit('Unexpected dynamic trajectory length')
    if vision or fusion is not None:
        extracted = re.findall(r'\[Instances\] frame=(\d+) boxes=(\d+) extract_ms=([\d.]+)', log)
        tracked = re.findall(r'\[InstanceTracks\] frame=(\d+) tracked=(\d+) speeds=(\d+) track_ms=([\d.]+)', log)
        displayed = re.findall(r'\[Perception\] frame=(\d+) .* instances=(\d+) speeds=(\d+)', log)
        observations = [x[:2] for x in extracted]
        detector = any(n['type'] == 'instance_fusion' for n in params)
        if detector:
            pass_count = 2 if fusion['require_sscrs'] else 1
            passes = re.findall(rf'\[PointPillars\] frame=(\d+) passes={pass_count} boxes=\d+ detect_ms=([\d.]+)', log)
            merged = re.findall(r'\[InstanceFusion\] frame=(\d+) occupancy=(\d+) matched=(\d+) '
                                r'added=(\d+) boxes=(\d+) merge_ms=([\d.]+)', log)
            if (not dynamic or [x[0] for x in passes] != expected or
                    [x[:2] for x in merged] != observations or
                    not all(any(int(x[i]) > 0 for x in merged) for i in (2, 3))):
                raise SystemExit('Missing PointPillars results or misaligned fusion')
            observations = [(x[0], x[4]) for x in merged]
            print(f'PointPillars mean={sum(float(x[1]) for x in passes)/count:.2f} ms, '
                  f'merge mean={sum(float(x[5]) for x in merged)/count:.3f} ms')
        if ([x[0] for x in extracted] != list(map(str, range(count))) or
                [x[:2] for x in tracked] != observations or
                [x[:3] for x in tracked] != displayed or int(tracked[0][2]) != 0 or
                not any(int(x[2]) > 0 for x in tracked) or
                bool(re.search(r'\[GaussianMap\] frame=.* boxes=[1-9]',log)) != dynamic or
                'track_replay' in log or ('DetectionInferNode' in log) != detector):
            raise SystemExit('Missing or mismatched occupancy tracks')
        elapsed = sum(float(a[2])+float(b[3]) for a,b in zip(extracted,tracked))/count
        print(f'Instance tracking: {sum(int(x[1]) for x in tracked)} observations, '
              f'{sum(int(x[2]) for x in tracked)} with speed, extraction + tracking mean={elapsed:.2f} ms')
    moving = any(int(count) for _, _, count in overlays)
    if ([f for f, _, _ in overlays] != list(map(str, range(count))) or len(plans) != count
            or not moving):
        raise SystemExit('Missing or misaligned occupancy, plans or unexpected track state')
    for (frame, shown, _), (points, valid) in zip(overlays, plans):
        if int(shown) != (int(points) if valid == 'true' else 0):
            raise SystemExit(f'Trajectory mismatch on frame {frame}')
    valid = sum(int(shown) > 0 for _, shown, _ in overlays)
    if not 0 < valid < count:
        raise SystemExit('Expected both valid and blocked paths on scene-0103')
    print(f'Overlays matched planner output on {count} frames, {valid} with a route')
m = dict(re.findall(r'(\w+)=([\d.]+)', stats[-1]))
video = json.loads(subprocess.check_output([
    'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
    '-show_entries', 'stream=nb_read_frames,avg_frame_rate,width,height',
    '-of', 'json', str(work/'replay.mp4')
]))['streams'][0]
if (int(m['maps']) != count or int(m['rendered']) != int(video['nb_read_frames'])
        or int(m['interpolated']) == 0 or Fraction(video['avg_frame_rate']) != 30
        or (video['width'], video['height']) != (960, 540)):
    raise SystemExit(f'Invalid replay: {video}')
# Allow 5% scheduling variation. Also require delivered frames, since an MP4
# can report the nominal 30 fps even if the renderer missed its deadlines.
if (float(m['map_hz']) < 9.5 or float(m['render_hz']) < 28.5
        or int(m['rendered']) < 113*loops or int(m['missed']) > 5*loops):
    raise SystemExit('10/30 Hz replay target missed')
print('PASS: real-time free view')
PY
