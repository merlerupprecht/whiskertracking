"""
Starts the pipeline on the cluster and processes exactly one video per job, so many videos can run in parallel. 
The video is chosen by its index in the sorted input folder, either with --index or automatically from SLURM_ARRAY_TASK_ID. 
--count prints the number of videos to size the job array.
"""
import argparse
import os
import sys
from src.config import load_config
from src import io
from src.pipeline import process_video

parser = argparse.ArgumentParser()
parser.add_argument("--paths", default="config/paths_cluster.py")
parser.add_argument("--params", default="config/params.py")
parser.add_argument("--index", type=int, default=None, help="video index (default: SLURM_ARRAY_TASK_ID)")
parser.add_argument("--count", action="store_true", help="only print the number of videos")
parser.add_argument("--analysis", nargs="+", choices=["whisker", "wall", "reach"], default=None)
args = parser.parse_args()

cfg = load_config(args.paths, args.params)
videos = io.list_videos(cfg.paths.input, cfg.video_pattern)
if args.count:
    print(len(videos))
    sys.exit(0)

index = args.index if args.index is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
if not 0 <= index < len(videos):
    raise SystemExit(f"Video index {index} not in 0..{len(videos) - 1} ({cfg.paths.input})")
process_video(videos[index], cfg, args.analysis)