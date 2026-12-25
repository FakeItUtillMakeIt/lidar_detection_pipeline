"""Render a small offline navigation replay without a GPU or display."""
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
    raise unittest.SkipTest("Navigation rendering requires NumPy and OpenCV")

from tools.visualization import render_navigation_conflict as conflict
from tools.visualization.render_navigation import (
    PALETTE,
    load_route,
    load_world_traffic,
    load_trajectory,
    rasterize_map,
    render,
)


class NavigationRender(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.database = self.root / "map.sqlite3"
        labels = np.zeros((32, 32, 16), np.uint8)
        labels[2:21, 10:21, 4] = 9
        labels[21:27, 10:21, 4] = 13
        labels[8:18, 6:10, 4] = 15
        with sqlite3.connect(self.database) as db:
            db.executescript("""
                CREATE TABLE metadata(id INTEGER PRIMARY KEY,version INTEGER,frame TEXT,res REAL);
                CREATE TABLE tiles(x INTEGER,y INTEGER,z INTEGER,labels BLOB NOT NULL,
                                   PRIMARY KEY(x,y,z)) WITHOUT ROWID;
                INSERT INTO metadata VALUES(1,1,'render-test',1.0);
            """)
            db.execute("INSERT INTO tiles VALUES(0,0,0,?)", (labels.tobytes(),))
        self.route = self.root / "route.csv"
        self.route.write_text(
            "index,x,y,z,clearance_m,heading_rad,arc_length_m\n"
            "0,2.5,15.5,4.5,2.0,0,0\n"
            "1,18.5,15.5,4.5,2.0,0,16\n")
        self.trajectory = self.root / "trajectory.csv"
        self.trajectory.write_text(
            "step,time_s,x,y,yaw_rad,speed_mps,steering_rad,throttle,brake,"
            "route_s,cross_track_m,remaining_m,route_segment\n"
            "0,0.0,2.5,15.5,0,0,0,0,0,0,0,16,0\n"
            "1,0.1,3.5,15.5,0,2,0,1,0,1,0,15,0\n"
            "2,0.2,4.5,15.5,0,2,0,1,0,2,0,14,0\n")
        self.summary = self.root / "summary.json"
        self.summary.write_text(json.dumps({
            "frame": "render-test",
            "route": {"resolution_m": 1.0, "length_m": 16.0},
            "vehicle": {"length_m": 3.0, "width_m": 1.5},
            "closed_loop": {
                "reached": True, "collision": False,
                "max_cross_track_m": 0.0, "goal_error_m": 0.0,
            },
        }))

    def test_renders_semantic_map_preview_and_standalone_html(self):
        route = load_route(self.route)
        trajectory = load_trajectory(self.trajectory, route)
        raster = rasterize_map(self.database, route, 600, 4.0)
        colors = {tuple(int(v) for v in color) for color in raster.image.reshape(-1, 3)}
        self.assertIn(tuple(int(v) for v in PALETTE[9]), colors)
        self.assertIn(tuple(int(v) for v in PALETTE[13]), colors)

        out = self.root / "render"
        manifest = render(self.database, self.route, self.trajectory, out,
                          summary_path=self.summary, follow_width=20.0,
                          max_map_width=600, map_scale=4.0, make_video=False)
        self.assertEqual(manifest["trajectory_steps"], 3)
        self.assertIsNone(manifest["video"])
        image = cv2.imread(str(out / "preview.png"))
        self.assertEqual(image.shape, (900, 1440, 3))
        page = (out / "navigation.html").read_text()
        self.assertIn("GLOBAL MAP NAVIGATION REPLAY", page)
        self.assertIn("render-test", page)
        self.assertIn("data:image/jpeg;base64,", page)
        self.assertNotIn("__NAV_DATA__", page)
        self.assertTrue((out / "visualization.json").is_file())

    def test_world_axes_align_map_and_traffic(self):
        raster = rasterize_map(self.database, load_route(self.route), 600, 4)
        def sample(x, y):
            return raster.image[int((raster.max_y-y)*raster.scale),
                                int((x-raster.min_x)*raster.scale)]
        np.testing.assert_array_equal(sample(4.5, 12.5), PALETTE[9])
        np.testing.assert_array_equal(sample(22.5, 12.5), PALETTE[13])
        np.testing.assert_array_equal(sample(12.5, 7.5), PALETTE[15])
        path = self.root / "traffic.jsonl"
        row = {"frame": "render-test", "time_ns": 1000000, "pose": [10, 20, np.pi / 2],
               "moving": [{"w": 4, "l": 2, "samples": [[3, 0, 0, .1]]}], "stationary": []}
        path.write_text(json.dumps(row))
        traffic = load_world_traffic({"world_replay": True, "perception": str(path),
                                      "frame": "render-test", "recording_duration_s": 0})
        np.testing.assert_allclose(np.mean(traffic[0][1][0], axis=0), [10, 23])

    def test_conflict_view_uses_sensor_axes_and_associated_frame(self):
        np.testing.assert_allclose(conflict.sensor_xy([10, 23], (10, 20, np.pi / 2)),
                                   [3, 0], atol=1e-6)
        self.trajectory.write_text(
            "step,x,y,yaw_rad,time_s,speed_mps,perception_frame,action,history_used,"
            "conflict_object,conflict_s\n"
            "12,3,15,0,1.2,2,7,emergency_brake,0,31,1.4\n")
        recording = self.root / "frames.jsonl"
        row = {"id": 7, "frame": "render-test", "pose": [2, 15, 0],
               "width": 2, "height": 2, "origin": [0, 0], "resolution": 1,
               "threshold": .5, "cost": [0, 1, 0, 0], "stationary": [],
               "moving": [{"id": 31, "w": 4, "l": 2, "samples": [[4, 2, 0, .1], [6, 2, 0, .2]]}]}
        recording.write_text(json.dumps(row))
        image = conflict.render(self.root, 12, recording)
        self.assertEqual(image.shape, (750, 1152, 3))
        self.assertTrue(np.any(np.all(image[118:658] == conflict.RED, axis=2)))
        row["id"] = 12
        recording.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "Missing perception frame"):
            conflict.render(self.root, 12, recording)

    def test_rejects_summary_from_another_map(self):
        summary = json.loads(self.summary.read_text())
        summary["frame"] = "other-map"
        self.summary.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "frame"):
            render(self.database, self.route, self.trajectory, self.root / "bad",
                   summary_path=self.summary, make_video=False)


if __name__ == "__main__":
    unittest.main()
