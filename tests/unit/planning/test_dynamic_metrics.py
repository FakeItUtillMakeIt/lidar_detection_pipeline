"""Check paired tracking metrics without loading nuScenes or a detector."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "nuscenes"))

try:
    import numpy as np
except ImportError:
    if __name__ == "__main__":
        sys.exit(77)
    raise unittest.SkipTest("nuScenes metrics require NumPy")

from evaluate_dynamic import score, tracking_totals


class DynamicMetrics(unittest.TestCase):
    def setUp(self):
        self.frames = []
        self.rows = []
        for i in range(4):
            time = (i + 1) * 1_000_000_000
            boxes = {"moving": (0, np.array([i, 0, 0])), "parked": (0, np.array([10, 0, 0]))}
            self.frames.append((time, np.eye(4), boxes))
            self.rows.append(
                {
                    "frame": i,
                    "time": time,
                    "dt": 1,
                    "steps": 3,
                    "objects": [
                        {"id": 1, "class": 0, "center": [i, 0], "forecast": []},
                        {"id": 2, "class": 0, "center": [10, 0], "forecast": []},
                    ],
                }
            )

    def test_unpredicted_target_is_counted_at_observed_position(self):
        missing = score(self.rows, None, self.frames)
        self.assertIsNone(missing["fde_m"])
        self.assertEqual(missing["eligible"], 2)
        self.assertEqual(missing["matched_fde_m"], 1.5)
        self.assertEqual(missing["moving_forecasts"], 0)
        self.rows[0]["objects"][0]["forecast"] = [[i * 2, 0] for i in range(4)]
        forecast = score(self.rows, None, self.frames)
        total = tracking_totals([missing, forecast])
        self.assertEqual(total["moving_forecasts"], 1)
        self.assertEqual(total["moving_targets"], 2)
        self.assertEqual(total["fde_m"], 3)
        self.assertEqual(total["matched_fde_m"], 1.5)

    def test_switch_and_transfer_have_different_meanings(self):
        self.rows[-1]["objects"][0]["id"] = 3
        self.rows[-1]["objects"][1]["id"] = 1
        result = score(self.rows, None, self.frames)
        self.assertEqual(result["id_switches"], 2)
        self.assertEqual(result["id_transfers"], 1)
        self.rows[-1]["objects"][0]["id"] = 1
        with self.assertRaisesRegex(ValueError, "Duplicate track ID"):
            score(self.rows, None, self.frames)


if __name__ == "__main__":
    unittest.main()
