"""Camera colour for measured LiDAR returns in a global map snapshot."""
import json

import cv2
import numpy as np

CAMERAS = {"CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"}


def cell_keys(xyz):
    # Sort by the complete signed 10 cm index without imposing a world origin.
    cells = np.floor(xyz.astype(float) * 10).astype(np.int64)
    return np.ascontiguousarray(cells).view("i8,i8,i8").ravel()


def rotation(yaw, pitch, roll):
    cy, cp, cr = np.cos([yaw, pitch, roll])
    sy, sp, sr = np.sin([yaw, pitch, roll])
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def project(xyz, projection, image):
    """Return visible scan indices, RGB and viewing quality in original image pixels."""
    h, w = image.shape[:2]
    p = np.asarray(projection, float).reshape(3, 4)
    if not np.isfinite(p).all() or np.linalg.matrix_rank(p[:, :3]) != 3:
        raise ValueError("Invalid camera projection")
    uvz = xyz @ p[:, :3].T + p[:, 3]
    idx = np.flatnonzero(uvz[:, 2] > .5)
    u, v, z = uvz[idx].T
    u, v = u/z, v/z
    inside = (u >= 1) & (v >= 1) & (u < w-1) & (v < h-1)
    idx, u, v, z = idx[inside], u[inside], v[inside], z[inside]
    # Use all scan returns as occluders, including vehicles excluded from the map.
    col, row = (u/4).astype(int), (v/4).astype(int)
    depth = np.full(((h+3)//4, (w+3)//4), np.inf, np.float32)
    np.minimum.at(depth, (row, col), z)
    near = cv2.erode(depth, np.ones((3, 3), np.uint8))[row, col]
    keep = z <= near + .30 + .025*z
    idx, u, v = idx[keep], u[keep], v[keep]
    rgb = image[np.rint(v).astype(int), np.rint(u).astype(int), ::-1]
    center = (2*u/w-1)**2 + (2*v/h-1)**2
    score = 1 / ((1 + center) * (5 + np.linalg.norm(xyz[idx], axis=1)))
    return idx, rgb, score


def colorize(db, scene, points):
    frames = json.loads((scene / "cameras.json").read_text())["frames"]
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='attitude'").fetchone():
        raise ValueError("Camera export requires recorded pitch and roll")
    poses = db.execute("SELECT frame,stamp_ns,x,y,z,yaw,pitch,roll FROM poses "
                       "LEFT JOIN attitude USING(run,frame) WHERE run=(SELECT max(run) FROM poses) "
                       "ORDER BY frame").fetchall()
    if not frames or len(poses) != len(frames):
        raise ValueError("Camera scene must match the complete latest run")
    keys = cell_keys(points["xyz"])
    order = keys.argsort()
    keys = keys[order]
    best = np.zeros(len(points), float)
    # Unknown colours use intensity, never the semantic palette.
    gray = np.clip(48 + 36*np.sqrt(points["intensity"].clip(0)), 48, 245).astype(np.uint8)
    points["rgb"] = gray[:, None]
    for i, (pose, frame) in enumerate(zip(poses, frames)):
        stamp = frame["lidar_timestamp"]
        cameras = frame["cameras"]
        if (pose[0] != i or frame["frame_id"] != i or stamp*1000 != pose[1]
                or not np.isfinite(np.asarray(pose[2:], float)).all()
                or len(cameras) != 6 or {c["name"] for c in cameras} != CAMERAS):
            raise ValueError(f"Invalid camera/pose pairing at frame {i}")
        xyz = np.fromfile(scene / "pointcloud" / f"{i:06d}.bin", "<f4").reshape(-1, 4)[:, :3]
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        world = (xyz @ rotation(*pose[5:]).T + pose[2:5]).astype(np.float32)
        scan = cell_keys(world)
        pos = np.minimum(keys.searchsorted(scan), len(keys)-1)
        matched = keys[pos] == scan
        dest = order[pos]
        for camera in cameras:
            skew = abs(camera["timestamp"] - stamp)
            if skew > 60000:
                raise ValueError(f"Camera timestamp mismatch at frame {i}")
            path = scene / camera["image"]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(path)
            idx, rgb, score = project(xyz, camera["projection"], image)
            score *= 1 - .25*skew/60000
            target = dest[idx]
            valid = matched[idx] & (score > best[target])
            target, score, rgb = target[valid], score[valid], rgb[valid]
            # Multiple returns can hit the same persistent cell within one scan.
            np.maximum.at(best, target, score)
            winners = best[target] == score
            points["rgb"][target[winners]] = rgb[winners]
    return best > 0
