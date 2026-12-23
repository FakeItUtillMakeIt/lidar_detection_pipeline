"""Exercise RGB export with a synthetic six-camera recording."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
try:
    import cv2
    import numpy as np
except ImportError:
    if __name__ == "__main__":
        sys.exit(77)
    raise unittest.SkipTest("RGB tests require NumPy and OpenCV")

from tools.visualization.export_global_map import SURFACE, rgb_layers, write_ply_header
from tools.visualization.surface_rgb import CAMERAS, colorize, rotation


class SurfaceRGB(unittest.TestCase):
    def test_pose(self):
        np.testing.assert_allclose(rotation(np.pi/2, 0, np.pi/2) @ [0, 1, 0], [0, 0, 1], atol=1e-8)

    def test_camera_pairing_occlusion_and_fields(self):
        with tempfile.TemporaryDirectory() as folder, sqlite3.connect(":memory:") as db:
            scene = Path(folder)
            db.executescript("""
                CREATE TABLE poses(run,frame,stamp_ns,x,y,z,yaw);
                INSERT INTO poses VALUES(1,0,150000000,-1,0,0,0);
                CREATE TABLE attitude(run,frame,pitch,roll);
                INSERT INTO attitude VALUES(1,0,0,0);
            """)
            (scene / "pointcloud").mkdir()
            scan = np.array([[0, 0, 3, 1], [0, 0, 9, 2], [0, 0, -5, 3]], "<f4")
            scan.tofile(scene / "pointcloud/000000.bin")
            img = np.zeros((32, 32, 3), np.uint8)
            img[16, 16] = [10, 20, 30]
            self.assertTrue(cv2.imwrite(str(scene / "frame.png"), img))
            cameras = [dict(name=name, timestamp=150000, image="frame.png",
                            projection=[10, 0, 16, 0, 0, 10, 16, 0, 0, 0, 1, 0]) for name in CAMERAS]
            manifest = dict(frames=[dict(frame_id=0, lidar_timestamp=150000, cameras=cameras)])
            path = scene / "cameras.json"
            path.write_text(json.dumps(manifest))
            points = np.zeros(3, SURFACE)
            points["xyz"] = scan[:, :3] - [1, 0, 0]
            points["label"] = [9, 10, 11]
            points["frames"] = 2
            points["intensity"] = scan[:, 3]
            with (scene / "semantic_surface.ply").open("wb") as f:
                write_ply_header(f, 3, "property uchar label\nproperty float intensity\nproperty uint observations\n")
                points.tofile(f)
            rgb_layers(db, scene, scene)
            for name, dtype in [("rgb_surface", "3<f4,3u1,<f4,<u4,u1"),
                                ("semantic_rgb_surface", "3<f4,3u1,u1,<f4,<u4,u1")]:
                with (scene / (name + ".ply")).open("rb") as f:
                    self.assertTrue(any(line == b"end_header\n" for line in f))
                    out = np.fromfile(f, dtype)
                np.testing.assert_array_equal(out["f0"], points["xyz"])
                np.testing.assert_array_equal(out["f1"][0], [30, 20, 10])
                np.testing.assert_array_equal(out["f1"][2], [110]*3)
                if name == "semantic_rgb_surface":
                    np.testing.assert_array_equal(out["f2"], points["label"])
                for key, expected in zip(out.dtype.names[-3:], [points["intensity"], points["frames"], [1, 0, 0]]):
                    np.testing.assert_array_equal(out[key], expected)
            cameras[0]["timestamp"] += 60001
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "timestamp"):
                colorize(db, scene, points)
            manifest["frames"][0]["lidar_timestamp"] += 1
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "pairing"):
                colorize(db, scene, points)


if __name__ == "__main__":
    unittest.main()
