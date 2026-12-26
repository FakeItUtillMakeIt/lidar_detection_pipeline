"""Run an isolated six-camera replay. Each invocation gets a fresh map and output directory."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=ROOT/"data/replay/fusion/scene-0103")
    parser.add_argument("--version", choices=(10,11,12,13,14,15,20), type=int, default=20)
    parser.add_argument("--native", action="store_true", help="Render the entire scene at 1280x720")
    parser.add_argument("--matched", action="store_true", help="One output per input, no interpolation")
    parser.add_argument("--capture", action="store_true", help="Export training samples using V1.2")
    parser.add_argument("--out", type=Path, help="New directory only, defaults to a temporary directory")
    args = parser.parse_args()
    version = 12 if args.capture else args.version
    scene = args.scene.resolve()
    manifest = scene/"cameras.json"
    frames = json.loads(manifest.read_text())["frames"]
    if not frames or not all(len(f["cameras"])==6 for f in frames):
        raise ValueError("Expected synchronized six-camera frames")
    if not (scene/"poses.csv").is_file() or not (scene/"pointcloud").is_dir():
        raise ValueError("Missing poses or LiDAR folder")
    if args.out:
        dest=args.out.resolve()
        dest.mkdir(parents=True, exist_ok=False)
    else:
        dest=Path(tempfile.mkdtemp(prefix="reality-"))
    print(dest, flush=True)
    config=json.loads((ROOT/"config/visualization/pipeline_reality_view.json").read_text())
    by_id={n["id"]:n["params"] for n in config["nodes"]}
    for p in by_id.values():
        for key,val in list(p.items()):
            if key in ("camera_manifest","timestamp_manifest"):
                p[key]=str(manifest)
            elif isinstance(val,str) and val.startswith(("../model/","../assets/")):
                p[key]=str(ROOT/val[3:])
    by_id["source"].update(input_path=str(scene/"pointcloud"),replay_hz=10 if version>=15 else 0)
    by_id["pose_estimator"]["pose_file"]=str(scene/"poses.csv")
    by_id["rolling"].update(map_frame=scene.name+"/lidar-0",global_map_path=str(dest/"map.sqlite3"))
    m,v=by_id["map"],by_id["map_vis"]
    m.update(reality_version=version,input_paced=version>=15)
    if version<20:
        m.pop("gaussian_network")
    if args.capture:
        m["gaussian_training_file"]=str(dest/"samples.bin")
    v.update(view3d_taa=version>=13,view3d_freshness=version>=15,
             video_path_3d=str(dest/"view.mp4"))
    if version<14:
        v.pop("view3d_vehicle_asset")
    if version<15 or args.native:
        v.update(view3d_environment_height=0)
    if version<15:
        v.update(view3d_delay_ms=175)
        if not args.native:
            v.update(render3d_width=960,render3d_height=540)
    if args.matched:
        v.update(view3d_render_hz=0,video_fps=10)
    (dest/"run.json").write_text(json.dumps(config,indent=2)+"\n")
    with (dest/"run.log").open("w") as log:
        subprocess.run([ROOT/"build/lidar_app","--config","run.json"],cwd=dest,
                       check=True,stdout=log,stderr=subprocess.STDOUT)
    text=(dest/"run.log").read_text(errors="replace")
    if "[error]" in text or not (dest/"view.mp4").stat().st_size:
        raise RuntimeError("Inspect "+str(dest/"run.log"))
    inferred=re.findall(r"\[GaussianHead\] frame=(\d+) predicted=(\d+)",text)
    if version==20 and (len(inferred)!=len(frames) or not any(int(n) for _,n in inferred)):
        raise RuntimeError("Missing Gaussian predictions. Inspect "+str(dest/"run.log"))
    for line in text.splitlines():
        if "[FreeView] maps=" in line:
            print(line)
    elapsed=sorted(map(float,re.findall(r"\[ReplayLatency\].*?total_ms=([\d.]+)",text)))
    if elapsed:
        print(f"First writes {len(elapsed)}/{len(frames)}, mean {statistics.mean(elapsed):.2f} ms,"
              f" P95 {statistics.quantiles(elapsed,n=100,method='inclusive')[94] if len(elapsed)>1 else elapsed[0]:.2f} ms")
    print(dest/"view.mp4")


if __name__=="__main__":
    main()
