"""
Starts the pipeline on a local computer and processes all videos in the input folder one after another. 
Uses config/paths_local.py and config/params.py. A single video or selected analysis can be chosen with --video and --analysis.
"""
import argparse
import time
from src.config import load_config
from src import io
from src.pipeline import process_video

parser = argparse.ArgumentParser()
parser.add_argument("--paths", default="config/paths_local.py")
parser.add_argument("--params", default="config/params.py")
parser.add_argument("--video", default=None)
parser.add_argument("--analysis", nargs="+", choices=["whisker", "wall", "reach"], default=None)
args = parser.parse_args()

cfg = load_config(args.paths, args.params)
videos = [args.video] if args.video else io.list_videos(cfg.paths.input, cfg.video_pattern)
if not videos:
    raise SystemExit(f"No videos found in {cfg.paths.input} ({cfg.video_pattern})")
print(f"{len(videos)} video(s), analysis: {args.analysis or cfg.analysis}")

t0 = time.perf_counter()
for v in videos:
    process_video(v, cfg, args.analysis)
print(f"\nAll done in {time.perf_counter() - t0:.1f} s. Results in {cfg.paths.output}")