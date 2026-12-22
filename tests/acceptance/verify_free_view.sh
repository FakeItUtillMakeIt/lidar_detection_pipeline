#!/usr/bin/env bash
# CPU-only rendering test with prepared scene-0103 and the native FlashOCC packets.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../build"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 - "$work" <<'PY'
import json
from pathlib import Path
import sys
work = Path(sys.argv[1])
for name, config, backend in [('orbit','free_view','raycast'),
                              ('surface','free_view','gaussian'),
                              ('raw','gaussian_view','gaussian'),
                              ('textures','gaussian_view','gaussian')]:
    data = json.loads(Path(f'../config/visualization/pipeline_{config}.json').read_text())
    viewer = next(node for node in data['nodes'] if node['type']=='free_view_visualizer')
    viewer['params'].update(view3d_renderer=backend, view3d_device='cpu',
                            render3d_width=480, render3d_height=270,
                            video_path_3d=str(work/f'{name}.mp4'))
    if name in ('raw', 'textures'):
        mapping = next(node for node in data['nodes'] if node['type']=='gaussian_map')
        mapping['params'].update(textured_surfaces=name=='textures')
        viewer['params'].update(view3d_ego_vehicle=name=='textures')
        if name=='textures':
            # Exercise the no-model path even on machines with cached depth grids.
            mapping['params']['surface_dir'] = str(work/'missing')
            viewer['params']['view3d_supersample'] = 2
    (work/f'{name}.json').write_text(json.dumps(data))
PY
for name in orbit surface raw textures; do
    timeout 180 ./lidar_app --config "$work/$name.json" > "$work/$name.log" 2>&1 ||
        { tail -30 "$work/$name.log"; exit 1; }
    frames=$(ffprobe -v error -select_streams v:0 -count_frames \
        -show_entries stream=nb_read_frames -of csv=p=0 "$work/$name.mp4")
    [[ "$frames" = 40 ]] || { echo "$name: expected 40 frames, got $frames"; exit 1; }
    echo "$name: $frames frames"
done
[[ $(grep -Ec 'cameras=6 raw=[1-9][0-9]* depth=0 boxes=0 points=[1-9]' "$work/raw.log") = 40 ]]
echo 'PASS: free view'
