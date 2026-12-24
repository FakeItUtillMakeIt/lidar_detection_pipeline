"""Compare pre-fit and post-fit renders from the same scene-0103 sensor frames."""
import argparse
import json
import shutil
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'config/mapping/pipeline_global_mapping.json'


def replay(folder, layer):
    folder.mkdir()
    config = json.loads(CONFIG.read_text())
    for node in config['nodes']:
        params = node['params']
        if 'global_map_path' in params:
            params.update(global_map_path=str(folder/'map.sqlite3'),
                          photometric_fit=True, photometric_cuda=True, photometric_reference=True)
        if 'evaluation_file' in params:
            params['evaluation_file'] = str(folder/'metrics.jsonl')
        if 'video_path_3d' in params:
            params.update(video_path_3d='', output_dir_3d=str(folder), view3d_render_hz=0,
                          video_fps=10, view3d_device='cuda', view3d_measured_only=layer,
                          view3d_perception=not layer, view3d_ego_vehicle=not layer)
    path = folder/'config.json'
    path.write_text(json.dumps(config, indent=2))
    with (folder/'run.log').open('w') as log:
        subprocess.run(['./lidar_app', '--async', '--config', str(path)], cwd=ROOT/'build',
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    report = (folder/'run.log').read_text()
    if 'backend=cuda' not in report or 'backend=cpu' in report:
        raise RuntimeError(f'CUDA optimizer unavailable in {folder}')
    for prefix in ('reference','view'):
        expected = [folder/f'{prefix}_{i:06}.png' for i in range(40)]
        if sorted(folder.glob(f'{prefix}_*.png')) != expected:
            raise RuntimeError(f'Incomplete frame sequence in {folder}')


def compare(out, name):
    stats = []
    empty = []
    for i in range(40):
        frames = [cv2.imread(str(out/name/f'{prefix}_{i:06}.png')) for prefix in ('reference','view')]
        if name == 'gaussians':
            # Exclude the title and inset. The CUDA clear colour is BGR 16,12,12.
            empty.append([np.all(f[50:,220:]==[16,12,12],axis=2).mean() for f in frames])
        diff = cv2.absdiff(*frames)
        stats.append([float(diff.mean()), float((diff.max(axis=2) >= 5).mean())])
        if i == 0:
            h, w = frames[0].shape[:2]
            cmd = ['ffmpeg', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                   '-s', f'{w*2}x{h+44}', '-r', '10', '-i', '-', '-c:v', 'libx264',
                   '-pix_fmt', 'yuv420p', '-crf', '12', '-movflags', '+faststart', str(out/f'{name}.mp4')]
            video = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        panel = cv2.copyMakeBorder(np.hstack(frames),44,0,0,0,cv2.BORDER_CONSTANT,value=(29,24,20))
        for j, mode in enumerate(('OFF','ON')):
            label = f'{name.upper()}   /   Dense + joint fit {mode}     {i:02d} / 39'
            cv2.putText(panel,label,(w*j+20,30),cv2.FONT_HERSHEY_SIMPLEX,.72,(245,235,210),1,cv2.LINE_AA)
        video.stdin.write(panel.tobytes())
        if i in (10,20,30,39):
            cv2.imwrite(str(out/f'{name}_{i}.png'),panel)
    video.stdin.close()
    if video.wait():
        raise RuntimeError('Video encoding failed')
    # Select a high-change crop to make small differences visible. This is
    # an absolute difference visualization, not an image-quality score.
    peak = int(np.argmax([row[1] for row in stats]))
    a, b = [cv2.imread(str(out/name/f'{prefix}_{peak:06}.png')) for prefix in ('reference','view')]
    heat = cv2.absdiff(a,b).max(axis=2)
    score = cv2.boxFilter(heat,cv2.CV_32F,(240,180),normalize=False,borderType=cv2.BORDER_CONSTANT)
    _,_,_,(x,y) = cv2.minMaxLoc(score)
    x, y = min(max(0,x-120),w-240), min(max(0,y-90),h-180)
    crops = []
    for image, label in ((a,'OFF'),(b,'ON'),
                         (cv2.applyColorMap(cv2.convertScaleAbs(heat,alpha=8),cv2.COLORMAP_INFERNO),
                          'ABS DIFF x8')):
        crop = cv2.resize(image[y:y+180,x:x+240],(480,360),interpolation=cv2.INTER_NEAREST)
        crop = cv2.copyMakeBorder(crop,44,0,0,0,cv2.BORDER_CONSTANT,value=(29,24,20))
        cv2.putText(crop,f'{label}   /   Frame {peak}',(16,30),cv2.FONT_HERSHEY_SIMPLEX,.7,
                    (245,235,210),1,cv2.LINE_AA)
        crops.append(crop)
    cv2.imwrite(str(out/f'{name}_detail.png'),np.hstack(crops))
    mae, fraction = np.mean(stats, axis=0)
    return dict(mean_absolute_difference=mae, fraction_at_least_5=fraction,
                empty_fraction=np.mean(empty,axis=0).tolist() if empty else None,
                detail_frame=peak, detail_origin=[x,y], frames=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'output/3dgs')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='compare-',dir=args.out.resolve()))
    print(out, flush=True)
    shutil.copyfile(Path(__file__).with_name("photometric_comparison.html"), out/"index.html")
    summary = {}
    for name in ('follow','gaussians'):
        replay(out/name, name=='gaussians')
        summary[name] = compare(out,name)
        (out/'difference.json').write_text(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
