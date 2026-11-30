# Usage: python object_in_reach.py tips_coordinates.csv wall_edge_coordinates.csv
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("tips_csv")
p.add_argument("wall_csv")
p.add_argument("--out", default="Data/Touch")
p.add_argument("--bin_size", type=int, default=10, help="grid density filter: cell size (px)")
p.add_argument("--min_hits", type=int, default=15, help="grid density filter: min. tips per cell")
p.add_argument("--min_rows", type=int, default=1, help="wall must reach the whiskers in >= this many grid rows")
p.add_argument("--n_frames", type=int, default=None, help="number of frames of the video (default: from the CSVs)")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
SIDES = ("left", "right")


def grid_density_mask(points, bin_size=10, min_hits=15):
   # same as filter_by_grid_density() in the whisker tracking script, but returns the mask
   if len(points) == 0:
       return np.zeros(0, bool)
   grid_coords = np.floor(points / bin_size).astype(int)
   _, inverse_idx, counts = np.unique(grid_coords, axis=0, return_inverse=True, return_counts=True)
   return counts[inverse_idx.ravel()] >= min_hits

tips = pd.read_csv(a.tips_csv)
wall = pd.read_csv(a.wall_csv)
for d in (tips, wall):
   d.columns = d.columns.str.strip()
   d["side"] = d["side"].astype(str).str.strip().str.lower()
wall = wall.dropna(subset=["x"])
n = a.n_frames or int(max(tips.frame.max(), wall.frame.max())) + 1
frames = np.arange(n)

result = pd.DataFrame({"frame": frames})
reach_rows, epochs, plot_data = [], [], {}

for side in SIDES:
   t = tips[tips.side == side].copy()
   w = wall[(wall.side == side) & (wall.frame < n)].copy()

   # ---------- grid density filter (identical to the tip distribution plot) ----------
   pts = t[["x_global", "y_global"]].to_numpy(np.float32)
   keep_mask = grid_density_mask(pts, a.bin_size, a.min_hits)
   t_keep = t[keep_mask].copy()
   t_keep["cy"] = np.floor(t_keep.y_global.to_numpy(np.float32) / a.bin_size).astype(int)
   keep = np.unique(np.floor(pts[keep_mask] / a.bin_size).astype(int), axis=0)

   # ---------- reach per grid row = outermost kept tip ----------
   reach = (t_keep.groupby("cy").x_global.min() if side == "left" else t_keep.groupby("cy").x_global.max())
   for cy, rx in reach.items():
       reach_rows.append(dict(side=side, y_from=cy * a.bin_size, y_to=(cy + 1) * a.bin_size, reach_x=rx))

   # ---------- wall in reach per frame ----------
   w["cy"] = np.floor(w.y / a.bin_size).astype(int)
   wall_row = (w.groupby(["frame", "cy"]).x.max() if side == "left" else w.groupby(["frame", "cy"]).x.min()).reset_index()
   wall_row = wall_row[wall_row.cy.isin(reach.index)]
   wall_row["reach_x"] = reach.loc[wall_row.cy].to_numpy()
   # left: wall edge at or right of the leftmost tip; right: wall edge at or left of the rightmost tip
   wall_row["inside"] = (wall_row.x >= wall_row.reach_x) if side == "left" else (wall_row.x <= wall_row.reach_x)
   rows_inside = wall_row.groupby("frame").inside.sum()
   in_reach = np.zeros(n, bool)
   in_reach[rows_inside.index[rows_inside >= a.min_rows].to_numpy()] = True

   wall_present = np.zeros(n, bool)
   wall_present[w.frame.unique()] = True
   result[f"wall_{side}"] = wall_present
   result[f"in_reach_{side}"] = in_reach

   runs = np.flatnonzero(np.diff(np.r_[0, in_reach.astype(int), 0]))
   for st, en in zip(runs[::2], runs[1::2]):
       epochs.append(dict(side=side, start_frame=st, end_frame=en - 1, n_frames=en - st))
   first = runs[0] if len(runs) else None
   plot_data[side] = (t_keep, reach, w[w.frame == first] if first is not None else None, first, in_reach, wall_present)
   print(f"{side:5s}: {len(t)} tips, {len(t_keep)} after grid filter ({len(keep)} cells) | "
         f"wall in {wall_present.sum()} frames | in reach {in_reach.sum()} frames ({len(runs) // 2} epochs)")

result["in_reach_any"] = result.in_reach_left | result.in_reach_right
result[["frame", "in_reach_left", "in_reach_right", "in_reach_any"]].to_csv(
   os.path.join(a.out, "object_in_reach.csv"), index=False)
pd.DataFrame(reach_rows).to_csv(os.path.join(a.out, "reach_profile.csv"), index=False)
pd.DataFrame(epochs, columns=["side", "start_frame", "end_frame", "n_frames"]).to_csv(
   os.path.join(a.out, "in_reach_epochs.csv"), index=False)


print(f"Saved in {a.out}: object_in_reach.csv, reach_profile.csv, in_reach_epochs.csv")