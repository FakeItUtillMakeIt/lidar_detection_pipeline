"""Exercise migration and CMake cleanup in an isolated project tree."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from migrate_runtime import migrate


class RuntimeLayout(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.build = self.root / "build"
        self.scene = self.build / "out/fusion/scene-0103/cameras.json"
        self.scene.parent.mkdir(parents=True)
        self.scene.write_text("input")
        self.video = self.build / "out/fusion/replay.mp4"
        self.video.write_text("video")

    def test_rebuild(self):
        migrate(self.root)
        self.assertFalse((self.root / "output").exists())
        migrate(self.root, apply=True)
        migrate(self.root, apply=True)
        self.assertEqual(self.scene.read_text(), "input")
        self.assertEqual(self.video.read_text(), "video")
        shutil.rmtree(self.build)
        self.assertEqual((self.root / "data/replay/fusion/scene-0103/cameras.json").read_text(), "input")
        self.assertEqual((self.root / "output/fusion/replay.mp4").read_text(), "video")
        (self.root / "CMakeLists.txt").write_text(
            'cmake_minimum_required(VERSION 3.18)\nproject(layout NONE)\n'
            f'include("{ROOT}/cmake/RuntimePaths.cmake")\n')
        subprocess.run(["cmake", "-S", self.root, "-B", self.build], check=True)
        self.assertEqual(self.video.read_text(), "video")
        self.assertEqual((self.build / "logs").resolve(), self.root / "output/logs")
        self.assertEqual((self.build / "sscrs_assets").resolve(), self.root / "assets/sscrs_assets")

    def test_conflict_prevents_any_moves(self):
        target = self.root / "data/replay/fusion/scene-0103"
        target.mkdir(parents=True)
        (target / "cameras.json").write_text("existing")
        with self.assertRaises(FileExistsError):
            migrate(self.root, apply=True)
        self.assertFalse((self.build / "out").is_symlink())
        self.assertEqual(self.scene.read_text(), "input")
        self.assertEqual((target / "cameras.json").read_text(), "existing")


if __name__ == "__main__":
    unittest.main()
