"""Synthetic loop, degeneracy and height checks without a recorded dataset."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
try:
    import numpy as np
    from tools.mapping.optimize_map import find_loops, optimize, register
except ImportError:
    if __name__ == "__main__":
        sys.exit(77)
    raise unittest.SkipTest("Pose graph tests require NumPy and SciPy")


class PoseGraph(unittest.TestCase):
    def test_return_closes_without_moving_anchor(self):
        rng = np.random.default_rng(8)
        points = rng.uniform([-10, -10, 0], [10, 10, 5], (1000, 3))
        states = np.zeros((11, 6))
        states[:, 0] = [0, 4, 8, 12, 16, 20, 16, 12, 8, 4, 0]
        states[:, 1] = np.linspace(0, .3, len(states))
        states[:, 2] = np.linspace(0, .2, len(states))
        loops = find_loops(states, lambda i: points)
        self.assertEqual(len(loops), 1)
        corrected = optimize(states, loops)
        np.testing.assert_array_equal(corrected[0], states[0])
        self.assertLess(np.linalg.norm(corrected[-1, :3]), .05)

    def test_flat_or_unrelated_geometry_is_rejected(self):
        points = np.random.default_rng(42).normal(size=(700, 3))
        self.assertIsNone(register(points, points + 15, np.eye(4)))
        points[:, 2] = 0
        self.assertIsNone(register(points, points, np.eye(4)))

    def test_plane_is_opt_in(self):
        states = np.zeros((12, 6))
        states[:, 0] = np.arange(12)
        states[:, 2] = np.linspace(0, 1, 12)
        np.testing.assert_array_equal(optimize(states, []), states)
        result = optimize(states, [], [0, 0, 1])
        self.assertLess(abs(result[-1, 2]), .2)
        np.testing.assert_allclose(result[:, :2], states[:, :2], atol=1e-6)
        with self.assertRaises(ValueError):
            optimize(states, [], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
