import os
import time
from . import io, reach
from .whisker import WhiskerTracker
from .wall import WallTracker

MAIN_OUTPUT = {"whisker": "tips_coordinates.csv", "wall": "wall_edge_coordinates.csv", "reach": "object_in_reach.csv"}

def process_video(video_path, cfg, analyses=None):
    analyses = analyses or cfg.analyses
    if "reach" in analyses:                                          # reach needs both CSVs
        for flag in ("tips_csv", "wall_edge_csv"):
            if not cfg.outputs[flag]:
                print(f"  note: OUTPUTS.{flag.upper()} switched on, because reach needs it")
                cfg.outputs[flag] = True
    out_root = cfg.paths.output
    results = {}
    print(f"\n=== {io.video_name(video_path)} ===")
    for name in ("whisker", "wall", "reach"):                        # reach last: needs whisker + wall
        if name not in analyses:
            continue
        folder = io.step_folder(out_root, video_path, name)
        main = os.path.join(folder, MAIN_OUTPUT[name])
        if not cfg.overwrite and os.path.exists(main):
            print(f"  {name}: exists, skipped")
            results[name] = main
            continue
        t0 = time.perf_counter()
        if name == "whisker":
            results[name] = WhiskerTracker(cfg).run(video_path, folder)
        elif name == "wall":
            results[name] = WallTracker(cfg).run(video_path, folder)
        else:
            tips_csv = os.path.join(io.step_folder(out_root, video_path, "whisker"), MAIN_OUTPUT["whisker"])
            wall_csv = os.path.join(io.step_folder(out_root, video_path, "wall"), MAIN_OUTPUT["wall"])
            for f in (tips_csv, wall_csv):
                if not os.path.exists(f):
                    raise FileNotFoundError(f"reach needs {f}: run the whisker and wall analyses first")
            results[name] = reach.run(tips_csv, wall_csv, io.video_info(video_path)["n_frames"], folder, cfg)
        print(f"  {name}: done in {time.perf_counter() - t0:.1f} s -> {folder}")
    return results