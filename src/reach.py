"""
Combines whisker and wall tracking into the wall-in-reach vector. 
For each side, the whisker reach is defined as the outer border of all tips of the video after the grid density filter. 
A frame is marked True if the wall edge lies at or within this reach in at least MIN_ROWS image rows.
"""
import os
import numpy as np
import pandas as pd
from . import io

SIDES = ("left", "right")

def grid_density_mask(points, bin_size=10, min_hits=100):
    '''
    This function divides the image into 10x10 grid cells and returns, for every point, whether its cell contains at least 100 points. Same filter as in the tip distribution plot.
    '''
    if len(points) == 0:
        return np.zeros(0, bool)
    grid = np.floor(points / bin_size).astype(int)
    _, inverse, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    return counts[inverse.ravel()] >= min_hits

def whisker_reach(tips, side, bin_size, min_hits):
    '''
    This function filters the tips of one side with the grid density mask and returns the outermost remaining tip for every grid row. 
    This defines the whisker reach of the whole video for that side.
    '''
    t = tips[tips.side == side]
    pts = t[["x_global", "y_global"]].to_numpy(np.float32)
    keep = t[grid_density_mask(pts, bin_size, min_hits)].copy()
    keep["cy"] = np.floor(keep.y_global.to_numpy(np.float32) / bin_size).astype(int)
    return keep.groupby("cy").x_global.min() if side == "left" else keep.groupby("cy").x_global.max()

def in_reach_vector(tips, wall, n_frames, bin_size, min_hits, min_rows=1):
    '''
    This function compares, for every frame and side, the wall edge with the whisker reach in each grid row. 
    Returns a table with one row per frame and the columns in_reach_left, in_reach_right and in_reach_any. Frames without a wall are False.
    '''
    out = pd.DataFrame({"frame": np.arange(n_frames)})
    for side in SIDES:
        reach = whisker_reach(tips, side, bin_size, min_hits)
        w = wall[(wall.side == side) & (wall.frame < n_frames)].dropna(subset=["x"]).copy()
        w["cy"] = np.floor(w.y / bin_size).astype(int)
        g = w.groupby(["frame", "cy"]).x
        row = (g.max() if side == "left" else g.min()).reset_index()
        row = row[row.cy.isin(reach.index)]
        row["reach_x"] = reach.loc[row.cy].to_numpy()
        row["inside"] = (row.x >= row.reach_x) if side == "left" else (row.x <= row.reach_x)
        n_inside = row.groupby("frame").inside.sum()
        v = np.zeros(n_frames, bool)
        v[n_inside.index[n_inside >= min_rows].to_numpy(dtype=int)] = True
        out[f"in_reach_{side}"] = v
    out["in_reach_any"] = out.in_reach_left | out.in_reach_right
    return out

def epochs(vec, side):
    '''
    This function groups consecutive True frames into episodes and returns their start frame, end frame and length.
    '''
    runs = np.flatnonzero(np.diff(np.r_[0, vec.astype(int), 0]))
    return [dict(side=side, start_frame=s, end_frame=e - 1, n_frames=e - s) for s, e in zip(runs[::2], runs[1::2])]

def run(tips_csv, wall_csv, n_frames, out_dir, cfg):
    '''
    This function reads the tips and wall csv files, computes the wall-in-reach vector and writes the outputs switched on in OUTPUTS. Returns the path of the in-reach csv.
    '''
    g, outputs = cfg.grid_filter, cfg.outputs
    tips, wall = io.read_csv(tips_csv), io.read_csv(wall_csv)
    vec = in_reach_vector(tips, wall, n_frames, g.bin_size, g.min_hits, cfg.reach.min_rows)
    csv_path = None
    if outputs.in_reach_csv:
        csv_path = io.write_csv(vec, os.path.join(out_dir, "object_in_reach.csv"))
    if outputs.in_reach_epochs_csv:
        ep = [e for s in SIDES for e in epochs(vec[f"in_reach_{s}"].to_numpy(), s)]
        io.write_csv(pd.DataFrame(ep, columns=["side", "start_frame", "end_frame", "n_frames"]),
                     os.path.join(out_dir, "in_reach_epochs.csv"))
    return csv_path