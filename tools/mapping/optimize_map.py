#!/usr/bin/env python3
"""Verify LiDAR loops, optimize a recorded pose graph and prepare a fresh map replay."""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]


def read_run(database, scene):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        version, frame = db.execute("SELECT version,frame FROM metadata WHERE id=1").fetchone()
        if version != 1 or not db.execute("SELECT 1 FROM sqlite_master WHERE name='attitude'").fetchone():
            raise ValueError("Need a new recording with pitch and roll")
        rows = db.execute("SELECT frame,stamp_ns,x,y,z,yaw,pitch,roll FROM poses "
                          "JOIN attitude USING(run,frame) WHERE run=(SELECT max(run) FROM poses) "
                          "ORDER BY frame").fetchall()
    manifest = json.loads((scene / "cameras.json").read_text())["frames"]
    if len(rows) < 2 or len(rows) != len(manifest):
        raise ValueError("Incomplete session")
    for i, (row, sample) in enumerate(zip(rows, manifest)):
        if (i != row[0] or i != sample["frame_id"] or row[1] != sample["lidar_timestamp"] * 1000
                or not (scene / "pointcloud" / f"{i:06d}.bin").is_file()):
            raise ValueError(f"Scene or timestamp mismatch at frame {i}")
    trajectory = np.array([r[2:] for r in rows], float)
    if not np.isfinite(trajectory).all():
        raise ValueError("Invalid pose")
    return frame, trajectory


def transforms(states):
    result = np.tile(np.eye(4), (len(states), 1, 1))
    result[:, :3, 3] = states[:, :3]
    result[:, :3, :3] = Rotation.from_euler("ZYX", states[:, 3:]).as_matrix()
    return result


def read_cloud(scene, i):
    xyz = np.fromfile(scene / "pointcloud" / f"{i:06d}.bin", "<f4").reshape(-1, 4)[:, :3]
    radius = np.linalg.norm(xyz, axis=1)
    # Exclude ego returns and road. Flat ground cannot verify a revisit.
    xyz = xyz[(radius > 3) & (radius < 45) & (xyz[:, 2] > -1.2) & (xyz[:, 2] < 6)]
    return xyz[np.unique(np.floor(xyz / .25), axis=0, return_index=True)[1]].astype(float)


def register(target, source, initial):
    """Trimmed point-to-point ICP, followed by symmetric overlap checks."""
    if min(len(source), len(target)) < 250:
        return None
    tree = cKDTree(target)
    t = initial.copy()
    for step in range(30):
        p = source @ t[:3, :3].T + t[:3, 3]
        distance, idx = tree.query(p)
        keep = distance < min(1.5 if step < 15 else .65, np.quantile(distance, .85) + .01)
        if keep.sum() < max(150, len(p) * .3):
            return None
        a, b = p[keep], target[idx[keep]]
        ca, cb = a.mean(axis=0), b.mean(axis=0)
        u, s, v = np.linalg.svd((a-ca).T @ (b-cb))
        if s[-1] < .02 * len(a):
            return None
        rot = v.T @ u.T
        if np.linalg.det(rot) < 0:
            return None
        delta = np.eye(4)
        delta[:3, :3], delta[:3, 3] = rot, cb - rot @ ca
        t = delta @ t
        if np.linalg.norm(delta - np.eye(4)) < 1e-5:
            break
    points = source @ t[:3, :3].T + t[:3, 3]
    for d in (tree.query(points)[0], cKDTree(points).query(target)[0]):
        if np.mean(d < .35) < .65 or np.median(d) > .20:
            return None
    change = t @ np.linalg.inv(initial)
    if (np.linalg.norm(change[:3, 3]) > 2 or
            Rotation.from_matrix(change[:3, :3]).magnitude() > np.deg2rad(8)):
        return None
    return t


def find_loops(states, load):
    poses = transforms(states)
    pos = states[:, :3]
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
    tree = cKDTree(pos)
    edges = []
    for j in range(len(pos)):
        if edges and dist[j] - dist[edges[-1][1]] < 5:
            continue
        candidates = [i for i in tree.query_ball_point(pos[j], 6)
                      if j-i >= 10 and dist[j]-dist[i] >= 25]
        candidates.sort(key=lambda i: np.linalg.norm(pos[i]-pos[j]))
        for i in candidates[:3]:
            t = register(load(i), load(j), np.linalg.inv(poses[i]) @ poses[j])
            if t is not None:
                edges.append((i, j, t))
                break
    return edges


def optimize(states, loops, normal=None):
    """Fix the first pose and preserve the measured pitch/roll of each scan."""
    if normal is None and not loops:
        return states.copy()
    base = transforms(states)
    edges = [(i, i+1, np.linalg.inv(base[i]) @ base[i+1]) for i in range(len(base)-1)]
    edges.extend(loops)
    src, dst = np.array([(i, j) for i, j, _ in edges]).T
    measurements = np.stack([t for _, _, t in edges])
    weights = np.ones((len(edges), 1))
    weights[len(base)-1:] = 2
    n = len(states)-1
    pattern = lil_matrix((4*len(edges) + (n if normal is not None else 0), n*4))
    for k, (i, j, _) in enumerate(edges):
        for index in (i, j):
            if index:
                pattern[k*4:k*4+4, (index-1)*4:index*4] = 1
    if normal is not None:
        normal = np.asarray(normal, float)
        if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-6:
            raise ValueError("Invalid plane normal")
        normal = normal / np.linalg.norm(normal)
        if abs(normal[2]) < .9:
            raise ValueError("Expected a nearly horizontal road")
        for i in range(n):
            pattern[4*len(edges)+i, i*4:i*4+3] = 1

    def unpack(x):
        out = states.copy()
        out[1:, :4] = x.reshape(n, 4)
        return out

    def residual(x):
        est = transforms(unpack(x))
        pred = np.linalg.inv(est[src]) @ est[dst]
        translation = (pred[:, :3, 3] - measurements[:, :3, 3]) / [.10, .10, .08]
        rotation = measurements[:, :3, :3].transpose(0, 2, 1) @ pred[:, :3, :3]
        yaw = Rotation.from_matrix(rotation).as_rotvec()[:, 2] / .01
        errors = (np.c_[translation, yaw] * weights).ravel()
        if normal is not None:
            errors = np.r_[errors, (est[1:, :3, 3] - est[0, :3, 3]) @ normal / .12]
        return errors

    result = least_squares(residual, states[1:, :4].ravel(), jac_sparsity=pattern.tocsr(),
                           loss="soft_l1", x_scale="jac", max_nfev=80)
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return unpack(result.x)


def replay_config(scene, output, frame, history=None):
    name = "global" if history is None else "lidar"
    cfg = json.loads((ROOT / f"config/mapping/pipeline_{name}_mapping.json").read_text())
    for node in cfg["nodes"]:
        params = node["params"]
        for key in ("input_path", "timestamp_manifest", "camera_manifest"):
            if key in params:
                params[key] = str(scene / Path(params[key]).name)
        if node["type"] == "pose_estimator":
            if history is None:
                params["pose_file"] = str(output / "optimized.csv")
            else:
                params.update(history_database=str(history), history_clouds=str(scene / "pointcloud"))
        if "global_map_path" in params:
            if history is None:
                params.update(map_frame=frame + "/optimized", global_map_path=str(output / "optimized.sqlite3"))
            else:
                params["global_map_path"] = str(output / "revisit-{session}.sqlite3")
        if "video_path_3d" in params:
            params["video_path_3d"] = str(output / ("rebuild.mp4" if history is None else "revisit.mp4"))
    return cfg


def prepare(database, scene, output, normal=None):
    frame, states = read_run(database, scene)
    loops = find_loops(states, lambda i: read_cloud(scene, i))
    corrected = optimize(states, loops, normal)
    output.mkdir(parents=True, exist_ok=False)
    matrices = transforms(corrected)[:, :3].reshape(-1, 12)
    np.savetxt(output / "optimized.csv", np.c_[np.arange(len(states)), matrices],
               fmt=["%d"] + ["%.10f"]*12)
    for name, history in [("rebuild", None), ("revisit", output / "optimized.sqlite3")]:
        cfg = replay_config(scene, output, frame, history)
        (output / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    stats = dict(frames=len(states), loops=[[int(i), int(j)] for i, j, _ in loops],
                 plane_normal=normal, max_dz=float(abs(states[:, 2]-corrected[:, 2]).max()))
    (output / "report.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--scene", type=Path, default=ROOT / "data/replay/fusion/scene-0103")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plane-normal", type=float, nargs=3, help="Optional flat-road normal in first scan axes")
    args = parser.parse_args()
    prepare(args.database.resolve(), args.scene.resolve(), args.output.resolve(), args.plane_normal)
