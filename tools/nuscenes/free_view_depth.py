"""Build optional, LiDAR-aligned RGB/depth samples for the free-view renderer."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def fit_disparity(pred, anchors):
    """Robust positive affine mapping from relative disparity to 1 / camera Z."""
    y, x = np.nonzero(anchors > 0)
    if len(x) < 32:
        return None
    a = np.column_stack((pred[y, x], np.ones(len(x))))
    b = 1.0 / anchors[y, x]
    keep = np.isfinite(a).all(1) & np.isfinite(b)
    for _ in range(4):
        if keep.sum() < 32:
            return None
        coef, _, rank, _ = np.linalg.lstsq(a[keep], b[keep], rcond=None)
        if rank < 2 or coef[0] <= 0:
            return None
        err = np.abs(a @ coef - b)
        keep &= err < max(.003, 3 * np.median(err[keep]))
    return pred * coef[0] + coef[1]


def aligned_depth(xyz, projection, pred, shape, stride):
    # Camera timestamps can differ from the LiDAR sweep. After ego-motion
    # compensation, roof returns can land inside the image as false anchors.
    xyz = xyz[(np.abs(xyz[:, 0]) >= 2.35) | (np.abs(xyz[:, 1]) >= 1.05)
              | (xyz[:, 2] <= -1.34)]
    uvz = xyz @ projection[:, :3].T + projection[:, 3]
    uvz = uvz[np.isfinite(uvz).all(1) & (uvz[:, 2] > 1.) & (uvz[:, 2] < 60)]
    uv = uvz[:, :2] / uvz[:, 2:]
    u, v = np.floor(uv / stride).astype(np.int64).T
    valid = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    anchors = np.full(shape, np.inf, np.float32)
    np.minimum.at(anchors, (v[valid], u[valid]), uvz[valid, 2])
    anchors[~np.isfinite(anchors)] = 0
    inv = fit_disparity(cv2.resize(pred, shape[::-1]), anchors)
    if inv is None:
        return None

    # Correct the global fit locally on continuous surfaces.
    trusted = (anchors > 0) & (np.abs(anchors * inv - 1) < .25)

    def blur(data):
        return cv2.GaussianBlur(data.astype(np.float32), (11, 11), 2.)

    weight = blur(trusted)
    offset = np.where(trusted, 1 / np.maximum(anchors, 1) - inv, 0)
    inv += blur(offset) / np.maximum(.001, weight)
    return inv, anchors, weight


def surface_depth(rgb, xyz, projection, pred):
    # Camera-Z in centimetres. Unanchored image regions are only for rendering
    # the current image, never retained in the metric point map.
    shape = tuple(n // 4 for n in rgb.shape[:2])
    fit = aligned_depth(xyz, projection, pred, shape, 4)
    if fit is None:
        return np.zeros(shape, dtype=np.uint16)
    inv = fit[0].astype(np.float32)
    inv = cv2.bilateralFilter(inv, 7, .008, 2.)
    depth = 100 / np.clip(inv, 1/90., 1/1.5)
    return np.where(np.isfinite(depth), np.rint(depth), 0).astype(np.uint16)


def supplement(rgb, xyz, projection, pred, stride):
    h, w = rgb.shape[:2]
    y, x = np.mgrid[stride//2:h:stride, stride//2:w:stride]
    fit = aligned_depth(xyz, projection, pred, x.shape, stride)
    if fit is None:
        return np.empty((0, 16), np.uint8)
    inv, anchors, weight = fit
    kernel = np.ones((3, 3), np.uint8)
    span = cv2.dilate(inv, kernel) - cv2.erode(inv, kernel)
    use = ((weight > .02) & (anchors == 0) & (span < .13 * inv)
           & (inv > 1/45.) & (inv < .5))
    z = 1. / inv[use]
    ray = np.column_stack((x[use]*z, y[use]*z, z))
    points = (ray - projection[:, 3]) @ np.linalg.inv(projection[:, :3]).T
    out = np.zeros((len(points), 16), np.uint8)
    out[:, :12] = points.astype('<f4').view(np.uint8)
    out[:, 12:15] = rgb[y[use], x[use]]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path, help='prepared nuScenes scene directory')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', default='depth-anything/Depth-Anything-V2-Small-hf')
    parser.add_argument('--stride', default=10, type=int)
    parser.add_argument('--size', default=294, type=int, help='short side for model input')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--local-only', action='store_true')
    parser.add_argument('--surface-dir', type=Path,
                        help='also save quarter-size camera depth grids for textured rendering')
    args = parser.parse_args()
    if not 4 <= args.stride <= 64 or not 56 <= args.size <= 1024:
        parser.error('stride must be 4..64 and size 56..1024')
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    processor = AutoImageProcessor.from_pretrained(args.model, local_files_only=args.local_only)
    model = AutoModelForDepthEstimation.from_pretrained(
        args.model, local_files_only=args.local_only).eval().to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.surface_dir:
        args.surface_dir.mkdir(parents=True, exist_ok=True)
    frames = json.loads((args.scene/'cameras.json').read_text())['frames']
    with torch.inference_mode():
        for frame in frames[:args.limit]:
            name = f"{frame['frame_id']:06d}.bin"
            xyz = np.fromfile(args.scene/'pointcloud'/name, '<f4').reshape(-1, 4)[:, :3]
            samples = []
            surfaces = []
            for cam in frame['cameras']:
                image = cv2.imread(str(args.scene/cam['image']))
                if image is None:
                    raise FileNotFoundError(cam['image'])
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                data = processor(images=rgb, size=dict(width=args.size, height=args.size),
                                 return_tensors='pt').to(args.device)
                pred = model(**data).predicted_depth[0].float().cpu().numpy()
                projection = np.asarray(cam['projection']).reshape(3, 4)
                samples.append(supplement(rgb, xyz, projection, pred, args.stride))
                if args.surface_dir:
                    surfaces.append(surface_depth(rgb, xyz, projection, pred))
            out = np.concatenate(samples)
            if len(out) > 2_000_000:
                raise ValueError('too many samples, increase --stride')
            tmp = args.out/(name+'.tmp')
            out.tofile(tmp)
            tmp.replace(args.out/name)
            if surfaces:
                tmp = args.surface_dir/(name+'.tmp.png')
                if not cv2.imwrite(str(tmp), np.vstack(surfaces)):
                    raise OSError(tmp)
                tmp.replace(args.surface_dir/Path(name).with_suffix('.png'))
            print(name, len(out), flush=True)


if __name__ == '__main__':
    main()
