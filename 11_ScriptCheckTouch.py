"""
Check the object-in-reach vector visually at its transitions.

For one side: computes the in-reach vector exactly as object_in_reach.py
(grid density filter -> reach per 10-px row -> wall edge at/beyond the reach in >= min_rows rows),
finds every transition (False -> True = "entry", True -> False = "exit") and saves for each one
 - 3 PNGs: frame before, at and after the transition (first frame with the new state),
   grayscale with CLAHE contrast (as in the whisker tracking), no lines
 - a 2 s video around the transition with overlay:
   yellow = wall edge, orange = whisker reach, red dots = tips of this frame, text = frame + state
all cropped to the whisker ROI of that side.

Usage
 python check_transitions.py tips_coordinates.csv wall_edge_coordinates.csv video.mp4 --side left
 python check_transitions.py tips.csv walls.csv video.mp4 --side right --kind exit --out Data/Transitions
"""
import os
import argparse
import cv2
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("tips_csv")
p.add_argument("wall_csv")
p.add_argument("video")
p.add_argument("--side", required=True, choices=["left", "right"])
p.add_argument("--kind", default="both", choices=["both", "entry", "exit"],
              help="entry = False->True, exit = True->False")
p.add_argument("--out", default="Data/Transitions")
p.add_argument("--clip_sec", type=float, default=2.0)
p.add_argument("--bin_size", type=int, default=10)
p.add_argument("--min_hits", type=int, default=15)
p.add_argument("--min_rows", type=int, default=1)
p.add_argument("--no_overlay", action="store_true", help="video without lines/text")
a = p.parse_args()

# whisker ROIs
ROI_Y = (240, 820)
ROI_X = {"left": (0, 360), "right": (1080, 1440)}
WALL_COLOR, REACH_COLOR, TIP_COLOR = (0, 255, 255), (0, 140, 255), (0, 0, 255)
side = a.side
OFFSET = 5


def grid_density_mask(points, bin_size=10, min_hits=15):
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
t = tips[tips.side == side].copy()
w = wall[(wall.side == side)].dropna(subset=["x"]).copy()

cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 200.0
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()
w = w[w.frame < n]

# ---------- reach (identical to object_in_reach.py) ----------
pts = t[["x_global", "y_global"]].to_numpy(np.float32)
keep = grid_density_mask(pts, a.bin_size, a.min_hits)
t_keep = t[keep].copy()
t_keep["cy"] = np.floor(t_keep.y_global.to_numpy(np.float32) / a.bin_size).astype(int)
reach = t_keep.groupby("cy").x_global.min() if side == "left" else t_keep.groupby("cy").x_global.max()

# ---------- in-reach vector ----------
w["cy"] = np.floor(w.y / a.bin_size).astype(int)
wall_row = (w.groupby(["frame", "cy"]).x.max() if side == "left" else w.groupby(["frame", "cy"]).x.min()).reset_index()
wall_row = wall_row[wall_row.cy.isin(reach.index)]
wall_row["reach_x"] = reach.loc[wall_row.cy].to_numpy()
wall_row["inside"] = (wall_row.x >= wall_row.reach_x) if side == "left" else (wall_row.x <= wall_row.reach_x)
rows_inside = wall_row.groupby("frame").inside.sum()
in_reach = np.zeros(n, bool)
in_reach[rows_inside.index[rows_inside >= a.min_rows].to_numpy()] = True

# ---------- transitions ----------
change = np.flatnonzero(np.diff(in_reach.astype(int))) + 1      # first frame with the new state
trans = [(f, "entry" if in_reach[f] else "exit") for f in change]
trans = [(f, k) for f, k in trans if a.kind == "both" or k == a.kind]
out_side = os.path.join(a.out, side)
os.makedirs(out_side, exist_ok=True)
pd.DataFrame([dict(transition=i + 1, kind=k, frame_before=f - OFFSET, frame_transition=f, frame_after=f + OFFSET,
                  time_s=round(f / fps, 3)) for i, (f, k) in enumerate(trans)]).to_csv(
   os.path.join(out_side, "transitions.csv"), index=False)
print(f"{side}: {in_reach.sum()} of {n} frames in reach, {len(trans)} transitions "
     f"({sum(k == 'entry' for _, k in trans)} entry, {sum(k == 'exit' for _, k in trans)} exit)")
for f, k in trans:
   print(f"  {k:5s} at frame {f} ({f / fps:.3f} s): frame {f - 1} = {in_reach[f - 1]}, frame {f} = {in_reach[f]}")
if not trans:
   raise SystemExit("No transitions found.")

# ---------- overlay ----------
x0, x1 = ROI_X[side]
y0, y1 = ROI_Y
wall_by_frame = {f: g.sort_values("y")[["x", "y"]].to_numpy() for f, g in w.groupby("frame")}
tips_by_frame = {f: g[["x_global", "y_global"]].to_numpy() for f, g in t.groupby("frame")}
reach_lines, cur, prev_cy = [], [], None                        # step line, interrupted where rows are missing
for cy, rx in reach.sort_index().items():
   if prev_cy is not None and cy != prev_cy + 1:
       reach_lines.append(np.array(cur, np.int32))
       cur = []
   cur += [(rx - x0, cy * a.bin_size - y0), (rx - x0, (cy + 1) * a.bin_size - y0)]
   prev_cy = cy
if cur:
   reach_lines.append(np.array(cur, np.int32))


clahe = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8))     # same as in the whisker tracking


def png_image(frame):
   # grayscale ROI with CLAHE contrast, no overlay
   gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
   return clahe.apply(gray)


def draw(frame, f):
   img = frame[y0:y1, x0:x1].copy()
   if a.no_overlay:
       return img
   cv2.polylines(img, reach_lines, False, REACH_COLOR, 1)
   if f in wall_by_frame:
       wp = wall_by_frame[f] - [x0, y0]
       cv2.polylines(img, [np.round(wp).astype(np.int32)], False, WALL_COLOR, 2)
   for tx, ty in tips_by_frame.get(f, []):
       cv2.circle(img, (int(tx - x0), int(ty - y0)), 3, TIP_COLOR, -1)
   state = "IN REACH" if in_reach[f] else "out of reach"
   cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
   cv2.putText(img, f"frame {f}  {f / fps:.3f} s  {state}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
               (0, 255, 0) if in_reach[f] else (200, 200, 200), 1, cv2.LINE_AA)
   return img


# ---------- which frames are needed ----------
half = int(round(a.clip_sec * fps / 2))
jobs = []
for i, (f, k) in enumerate(trans):
   folder = os.path.join(out_side, f"transition_{i + 1:02d}_{k}_frame_{f}")
   os.makedirs(folder, exist_ok=True)
   jobs.append(dict(f=f, folder=folder, start=max(f - half, 0), end=min(f + half, n - 1), writer=None))
need = set()
for j in jobs:
   need.update(range(j["start"], j["end"] + 1))
last = max(need)

# ---------- read the video once, sequentially (exact frame numbers) ----------
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
cap = cv2.VideoCapture(a.video)
for idx in range(last + 1):
   if idx not in need:
       if not cap.grab():
           break
       continue
   ok, frame = cap.read()
   if not ok:
       break
   for j in jobs:
       if j["start"] <= idx <= j["end"]:
           img = draw(frame, idx)
           if j["writer"] is None:
               j["writer"] = cv2.VideoWriter(os.path.join(j["folder"], "clip_2s.mp4"), fourcc, fps,
                                             (img.shape[1], img.shape[0]))
           j["writer"].write(img)
           for name, ff in (("1_before", j["f"] - OFFSET), ("2_transition", j["f"]), ("3_after", j["f"] + OFFSET)):
               if idx == ff:
                   cv2.imwrite(os.path.join(j["folder"], f"{name}_frame_{ff}.png"), png_image(frame))
cap.release()
for j in jobs:
   if j["writer"] is not None:
       j["writer"].release()
print(f"Saved in {out_side}: transitions.csv + one folder per transition (3 PNGs, clip_2s.mp4)")