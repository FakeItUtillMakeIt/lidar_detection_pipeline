#!/usr/bin/env python3
"""Move legacy runtime files out of the standard CMake trees, without overwriting results."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = {
    "sscrs_assets": "assets/sscrs_assets",
    "occrwkv_assets": "assets/occrwkv_assets",
    "sscrs_ref": "external/sscrs_ref",
    "occrwkv_ref": "external/occrwkv_ref",
}


def plan(root):
    moves, links = [], []
    targets = set()

    def add(src, dst):
        if dst in targets or dst.is_symlink() or (dst.exists() and
                not (src.is_dir() and dst.is_dir() and not any(dst.iterdir()))):
            raise FileExistsError(f"Conflicting destination: {dst}")
        targets.add(dst)
        moves.append((src, dst))

    for name in ("build", "build-perception", "build-offline-view"):
        tree = root / name
        if not tree.is_dir() or tree.is_symlink():
            continue
        paths = dict(RESOURCES, out="output", logs="output/logs")
        for key, dest in paths.items():
            src, dst = tree / key, root / dest
            if src.is_symlink() or not src.exists():
                continue
            if key == "out":
                for child in src.iterdir():
                    add(child, dst / child.name)
            elif key == "logs" and name != "build":
                add(src, dst / name)
            else:
                add(src, dst)
            links.append((src, dst))
    replay = []
    for src, dst in replay_files(root, {dst: src for src, dst in moves}):
        if dst in targets or dst.exists() or dst.is_symlink():
            raise FileExistsError(f"Conflicting replay: {dst}")
        targets.add(dst)
        replay.append((src, dst))
    return moves, links, replay


def relocate_venv(old, new):
    # Only update text launchers inside the moved environment. Never follow a
    # symlink into the system Python installation.
    env = new / "venv"
    if env.is_symlink() or not (env / "bin").is_dir():
        return
    for path in [env / "pyvenv.cfg", *(env / "bin").iterdir()]:
        if path.is_symlink() or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" not in data and bytes(old) in data:
            path.write_bytes(data.replace(bytes(old), bytes(new)))


def replay_files(root, sources):
    for name in ("flashocc", "fusion", "vision", "free_view", "dynamic_eval", "instances_extra", "motion_holdout"):
        output = root / "output" / name
        folder = sources.get(output, output)
        if not folder.is_dir() or folder.is_symlink():
            continue
        for src in folder.iterdir():
            if src.is_symlink():
                continue
            if (src.name in ("tracks.json", "scenes.json") or
                    (name == "free_view" and src.name in ("depth", "quality")) or
                    (src.name.startswith("scene-") and (src / "cameras.json").is_file())):
                yield output / src.name, root / "data/replay" / name / src.name


def migrate(root, apply=False):
    moves, links, replay = plan(root)
    for src, dst in moves:
        print(f"{src.relative_to(root)} -> {dst.relative_to(root)}")
        if apply:
            if dst.is_symlink() or (dst.exists() and not dst.is_dir()):
                raise FileExistsError(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
            if dst.parent == root / "external":
                relocate_venv(src, dst)
    if not apply:
        for src, dst in replay:
            print(f"{src.relative_to(root)} -> {dst.relative_to(root)}")
        print("Preview only. Use --apply to move the files.")
        return
    for src, dst in links:
        if src.exists():
            src.rmdir()  # only the now-empty out/ directory
        dst.mkdir(parents=True, exist_ok=True)
        src.symlink_to(os.path.relpath(dst, src.parent), target_is_directory=True)
    shared = root / "external/sscrs_ref/venv"
    old = root / "build/occrwkv_ref/venv"
    if shared.is_symlink() and Path(os.path.abspath(shared.parent / os.readlink(shared))) == old:
        shared.unlink()
        shared.symlink_to("../occrwkv_ref/venv", target_is_directory=True)
    for src, dst in replay:
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(f"Conflicting replay: {dst}")
        print(f"{src.relative_to(root)} -> {dst.relative_to(root)}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        src.symlink_to(os.path.relpath(dst, src.parent), target_is_directory=dst.is_dir())
        if dst.name == "scenes.json":
            dst.write_text(dst.read_text().replace(str(root / "build/out" / dst.parent.name), str(dst.parent)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="perform the migration")
    migrate(ROOT, parser.parse_args().apply)
