"""Learn per-splat parameters from the next synchronized LiDAR and RGB observations."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn


def project(pts, proj, w, h, margin):
    p = pts @ proj[:, :3].T + proj[:, 3]
    z = p[:, 2]
    uv = p[:, :2] / np.maximum(.1, z[:, None])
    keep = (z > 1.5) & (uv >= margin).all(1) & (uv < [w-margin, h-margin]).all(1)
    return uv[keep].astype(int), z[keep], keep


def pairs(root, samples):
    frames = json.loads((root/"cameras.json").read_text())["frames"]
    poses = np.loadtxt(root/"poses.csv", dtype=np.float32)
    rows = np.fromfile(samples, "<f4").reshape(-1, 20)
    assert np.isfinite(rows).all() and np.all(np.diff(rows[:, 0]) >= 0)
    offsets = np.searchsorted(rows[:, 0], np.arange(len(frames)))
    # Exclude boundary pairs. No next-frame label overlaps the validation interval.
    split = int(.8*len(frames))
    for i in range(1, len(frames)):
        if i == split:
            continue
        assert poses[i, 0] == frames[i]["frame_id"] == i
        t = poses[i, 1:].reshape(3, 4)
        lidar = np.fromfile(root/f"pointcloud/{i:06d}.bin", "<f4").reshape(-1,4)[:, :3]
        group = rows[offsets[i-1]:offsets[i]]
        for k, cam in enumerate(frames[i]["cameras"]):
            src = group[group[:, 1] == k]
            if not len(src):
                continue
            img = cv2.imread(str(root/cam["image"]), cv2.IMREAD_REDUCED_COLOR_4)
            h,w = img.shape[:2]
            proj = np.array(cam["projection"], np.float32).reshape(3,4)
            proj[:2] *= .25
            uv, z, _ = project(lidar, proj, w, h, 0)
            zbuf = np.full(((h+2)//3, (w+2)//3), np.inf, np.float32)
            np.minimum.at(zbuf, (uv[:,1]//3,uv[:,0]//3), z)
            local = (src[:,2:5]-t[:,3]) @ t[:,:3]
            xy, d, ok = project(local, proj, w, h, 3)
            x,y = xy.T
            delta = zbuf[y//3,x//3]-d
            valid = np.isfinite(delta)
            if not valid.any():
                continue
            x,y = x[valid],y[valid]
            src = src[ok][valid]
            delta,d = delta[valid],d[valid]
            depth_conf = np.exp(-np.abs(delta)/(.18+.018*d))
            # Five observed colours, one at the centre plus four around the footprint.
            px = img[y[:,None]+[0,0,0,-2,2],x[:,None]+[0,2,-2,0,0],::-1]
            err = np.abs(px-src[:,None,5:8]).mean(2)
            target = np.exp(-err/42) * depth_conf[:,None]
            # Positive residual increases depth. Ignore disocclusions and large baseline errors.
            shift = np.clip(delta/.15,-1,1)
            weight = (np.abs(delta)<.30) * np.exp(-err[:,0]/30)
            yield np.column_stack((src[:,8:], target, shift, weight,
                                   np.full(len(src),i>split))).astype(np.float32)


def loss(raw, obs):
    # Approximate alpha footprint in held-out image space with unit tap spacing.
    a = torch.sigmoid(raw[:,0:1])
    sigma = .40+1.40*torch.sigmoid(raw[:,1:2])
    taps = torch.cat((a,(a*torch.exp(-.5/sigma.square())).expand(-1,4)),1)
    residual = (torch.tanh(raw[:,2])-obs[:,5]).square()
    return (taps-obs[:,:5]).square().mean()+.20*(residual*obs[:,6]).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene",type=Path)
    p.add_argument("samples",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--cache",type=Path,help="Optional output for inspecting projected labels")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(27)
    rows = np.concatenate(list(pairs(args.scene,args.samples)))
    if args.cache:
        np.save(args.cache,rows)
    data = torch.from_numpy(rows)
    train = data[data[:,-1]==0]
    val = data[data[:,-1]==1]
    assert len(train)>1000 and len(val)>100 and torch.isfinite(data).all()
    model = nn.Sequential(nn.Linear(12,16), nn.ReLU(), nn.Linear(16,3))
    # Fit a constant predictor with the same objective as an independent baseline.
    constant = nn.Parameter(torch.zeros(1,3))
    opt = torch.optim.Adam([*model.parameters(),constant],lr=.008)
    for epoch in range(20):
        for b in train[torch.randperm(len(train))].split(4096):
            error = loss(model(b[:,:12]),b[:,12:])+loss(constant.expand(len(b),3),b[:,12:])
            opt.zero_grad()
            error.backward()
            opt.step()
    with torch.no_grad():
        score = loss(model(val[:,:12]),val[:,12:]).item()
        baseline = loss(constant.expand(len(val),3),val[:,12:]).item()
    metrics = dict(scene=args.scene.name,training=len(train),validation=len(val),
                   validation_loss=score,constant_loss=baseline)
    print(metrics,flush=True)
    if not score < baseline:
        raise ValueError("No validation gain over a constant predictor")
    result = dict(format="rv-gs-12-16-3-v1",metrics=metrics,
                  layers=[dict(weight=m.weight.detach().tolist(),bias=m.bias.detach().tolist())
                          for m in (model[0],model[2])])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
