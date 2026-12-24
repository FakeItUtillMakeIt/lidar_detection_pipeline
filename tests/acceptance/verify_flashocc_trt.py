#!/usr/bin/env python3
"""Run scene-0103 without packet inputs, then optionally compare with a reference."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'build'


def run(work, config, *flags):
    path = work / 'pipeline.json'
    path.write_text(json.dumps(config))
    return subprocess.run([BUILD / 'lidar_app', '--config', path, *flags],
                          cwd=work, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=60)


def verify(work, reference):
    # Only expose online inputs, without any offline packet directory.
    replay = work.parent / 'data/replay'
    replay.mkdir(parents=True)
    (replay / 'flashocc').symlink_to(ROOT / 'data/replay/flashocc', target_is_directory=True)
    config = json.loads((ROOT / 'config/integrated/pipeline_gaussian_planning.json').read_text())
    nodes = {n['id']: n for n in config['nodes']}
    occ = nodes['occ_infer']
    if occ['type'] != 'flashocc_trt_infer' or 'input_dir' in occ['params']:
        raise SystemExit('Expected an online FlashOCC node')
    occ['params']['dump_dir'] = 'prediction'
    occ['id'] = 'infer'
    config['nodes'] = [nodes['source'], occ]
    config['edges'] = [{'from': 'source', 'to': 'infer'}]
    result = run(work, config)
    ids = re.findall(r'\[FlashOCC\] frame=(\d+) cameras=6 ', result.stdout)
    if result.returncode or ids != list(map(str, range(40))):
        raise SystemExit(result.stdout[-2400:])

    matched = intersection = union = 0
    for i in range(40):
        name = f'{i:06d}.bin'
        out = np.fromfile(work / 'prediction' / name, dtype=np.uint8)
        if out.size != 640000 or out.max() > 19 or out.min() != 0 or not out.any():
            raise SystemExit(f'Invalid 200x200x16 labels on frame {i}')
        if reference:
            ref = np.fromfile(reference / name, dtype=np.uint8)
            if ref.size != out.size:
                raise SystemExit(f'Invalid reference size on frame {i}')
            equal = np.count_nonzero(out == ref)
            both = np.count_nonzero((out != 0) & (ref != 0))
            either = np.count_nonzero((out != 0) | (ref != 0))
            if equal / out.size < .99 or both / either < .98:
                raise SystemExit(f'Frame {i}: agreement={equal/out.size:.5f} IoU={both/either:.5f}')
            matched += equal
            intersection += both
            union += either
    if reference:
        print(f'Label agreement={matched/(40*640000):.5%} occupied IoU={intersection/union:.5%}')

    # A present but corrupt image must stop fan-out before tracks can trigger A*.
    config = json.loads((ROOT / 'config/integrated/pipeline_gaussian_planning.json').read_text())
    nodes = {n['id']: n for n in config['nodes']}
    keep = {'source', 'infer', 'occ_infer', 'costmap', 'tracks', 'planner'}
    config['nodes'] = [nodes[n] for n in nodes if n in keep]
    config['edges'] = [e for e in config['edges'] if e['from'] in keep and e['to'] in keep]
    params = nodes['occ_infer']['params']
    source = BUILD / params['camera_manifest']
    manifest = json.loads(source.read_text())
    for frame in manifest['frames']:
        for cam in frame['cameras']:
            cam['image'] = str(source.parent / cam['image'])
    (work / 'bad.jpg').write_bytes(b'bad jpeg')
    manifest['frames'][0]['cameras'][0]['image'] = 'bad.jpg'
    (work / 'bad.json').write_text(json.dumps(manifest))
    params['camera_manifest'] = 'bad.json'
    for flags in [(), ('--async',)]:
        result = run(work, config, *flags)
        if (result.returncode != 1 or '[FlashOCC] failed frame=0' not in result.stdout
                or 'Generated trajectory' in result.stdout):
            raise SystemExit(f'Unexpected failure handling {flags}: {result.stdout[-2400:]}')
    print('PASS: 40 online predictions, corrupt image stops sync and async planning')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, help='optional native packet directory')
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)/'build'
        work.mkdir()
        (work.parent/'model').symlink_to(ROOT/'model', target_is_directory=True)
        verify(work, args.reference)
