import os
import glob
import csv
import time
import argparse
from collections import deque
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, gaussian_filter1d

parser = argparse.ArgumentParser()
parser.add_argument("--video", type=str, default=None)
parser.add_argument("--input_folder", type=str, default="Data/Input_Cut")
parser.add_argument("--output_folder", type=str, default="Data/Output_Walls")
args = parser.parse_args()

# ROI (walls enter from the outer image border)
ROI_Y = (240, 820)
ROI_X = {"left": (0, 600), "right": (840, 1440)}

# Parameters
EDGE_MODE = {"left": "gradient", "right": "bright"}   # bright: wall clearly brighter than its surroundings (threshold)
BRIGHT_TH = 55    # bright mode: min. grayscale value of the wall
MIN_RUN = 15      # bright mode: min. width of the bright wall band per row (px)
GRAD_TH = 12      # min. brightness step (gamma image) that counts as wall edge
STEP = 6          # brightness step is measured over 2*STEP px
REFINE = 40       # edge = strongest step within REFINE px after the first strong step
MIN_LEVEL = 8     # min. brightness just inside the wall (rejects empty black background)
MAX_JUMP = 20     # max. wall movement per frame (px); larger jumps = detection error
START_ROWS = 0.85 # clear edge: found consistently in >= 85 % of rows (rejects background structures)
START_FRAMES = 10 # new/lost wall: (re)start from clear edge seen in this many frames in a row
SHAPE_FRAMES = 300 # wall shape = median of the first SHAPE_FRAMES clear frames of this wall (rigid wall)
MIN_SHIFT_ROWS = 0.2  # move wall if >= 20 % of rows agree with it (within MAX_JUMP), otherwise keep it
MIN_WIDTH = 70    # wall is present if its edge is (median) at least this far from the image border (px)
MOVE_WIN = 51     # median filter (frames) on the tracked position before finding static phases
STATIC_BAND = 30  # static phase: position stays within +-STATIC_BAND px (driving walls leave this band within a few frames)
MIN_STATIC = 100  # static phase must last >= MIN_STATIC frames -> wall position fixed (constant)
MIN_DRIVE = 20    # driving phase: straight line (constant speed) if >= MIN_DRIVE frames are tracked
DRIVE_TOL = 10    # tracked positions further than DRIVE_TOL px from the line are ignored for the fit
MERGE_GAP = 20    # static phases less than MERGE_GAP frames apart are one phase (real driving takes longer)
MOTION_TH = 8     # pixel counts as moving if it changes > MOTION_TH between frames (whiskers)
MOTION_Q = 0.002  # static wall edge may not cover pixels that move in >= MOTION_Q of the frames (visible whiskers)
MOTION_TOL = 5    # only correct the static edge if moving whiskers reach > MOTION_TOL px into the wall
CSV_Y_STEP = 5    # edge coordinates in CSV every CSV_Y_STEP rows (full resolution in .npz)
LINE_COLOR = (0, 255, 255)

GAMMA = (np.sqrt(np.arange(256) / 255.0) * 255).astype(np.uint8)   # brightens dark walls
KERNEL = np.ones((11, 3), np.uint8)                                 # removes thin whiskers
SIDES = ("left", "right")
YS = np.arange(*ROI_Y)


def remove_outliers(d):
   # d: distance of wall edge from the image border per row (NaN = no edge)
   y = np.arange(len(d))
   ok = ~np.isnan(d)
   if ok.sum() < 20:
       return np.full_like(d, np.nan)
   coarse = median_filter(np.interp(y, y[ok], d[ok]), 61, mode="mirror")
   return np.where(np.abs(d - coarse) < 30, d, np.nan)


def smooth(d):
   y = np.arange(len(d))
   ok = ~np.isnan(d)
   if ok.sum() < 20:
       return d
   lo, hi = y[ok].min(), y[ok].max()
   seg = np.interp(y[lo:hi + 1], y[ok], d[ok])            # close gaps between valid rows
   out = np.full_like(d, np.nan)
   out[lo:hi + 1] = gaussian_filter1d(median_filter(seg, 15, mode="nearest"), 3, mode="nearest")
   return out


def bright_edge(raw):
   # raw: ROI (outer border at x = 0); edge = inner end of the first bright band seen from the border
   m = (cv2.GaussianBlur(raw, (5, 5), 0) >= BRIGHT_TH).astype(np.uint8)
   m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))   # remove whiskers
   m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, MIN_RUN), np.uint8)) > 0                    # only bands >= MIN_RUN px
   has = m.any(axis=1)
   start = np.argmax(m, axis=1)
   m = m | (np.arange(m.shape[1])[None, :] < start[:, None])   # ignore (dark) part before the band
   end = np.where(m.all(axis=1), m.shape[1], np.argmax(~m, axis=1))
   return np.where(has, end - 1, np.nan).astype(np.float32)


def detect_edge(frame, side):
   x0, x1 = ROI_X[side]
   raw = cv2.cvtColor(frame[ROI_Y[0]:ROI_Y[1], x0:x1], cv2.COLOR_BGR2GRAY)
   if EDGE_MODE[side] == "bright":
       d = remove_outliers(bright_edge(raw if side == "left" else raw[:, ::-1]))
       return smooth(d), np.mean(~np.isnan(d))
   g = cv2.LUT(raw, GAMMA)
   g = cv2.morphologyEx(g, cv2.MORPH_OPEN, KERNEL)
   g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, KERNEL)
   g = cv2.GaussianBlur(g, (0, 0), sigmaX=2, sigmaY=4).astype(np.float32)
   level = cv2.blur(raw, (30, 9)).astype(np.float32)
   if side == "right":                                     # mirror => outer border always at x = 0
       g, level = g[:, ::-1], level[:, ::-1]

   grad = np.abs(g[:, 2 * STEP:] - g[:, :-2 * STEP])
   hit = grad > GRAD_TH
   first = np.argmax(hit, axis=1)                          # first strong edge seen from the border
   win = np.clip(first[:, None] + np.arange(REFINE)[None, :], 0, grad.shape[1] - 1)
   dist = win[np.arange(len(first)), np.argmax(np.take_along_axis(grad, win, axis=1), axis=1)] + STEP
   inside = level[np.arange(len(dist)), np.clip(dist - 20, 0, None)]
   d = np.where(hit.any(axis=1) & (inside > MIN_LEVEL), dist, np.nan).astype(np.float32)
   d = remove_outliers(d)
   return smooth(d), np.mean(~np.isnan(d))                 # edge per row, fraction of rows with consistent edge


def to_x(d, side):
   x0, x1 = ROI_X[side]
   return x0 + d if side == "left" else x1 - 1 - d


def save_plot(path, x_inner, width, base_name):
   plt.figure(figsize=(14, 5))
   plt.plot(x_inner["left"], color="royalblue", linewidth=1, label="Left wall edge")
   plt.plot(x_inner["right"], color="darkorange", linewidth=1, label="Right wall edge")
   plt.ylim(0, width)
   plt.title(f"Wall edge position (innermost point) – {base_name}")
   plt.xlabel("Frame")
   plt.ylabel("x coordinate (Pixel)")
   plt.grid(True, alpha=0.3)
   plt.legend(loc="upper right")
   plt.tight_layout()
   plt.savefig(path, dpi=150)
   plt.close()


def first_motion(motion, side):
   # distance from the outer border of the first moving pixel per row (NaN = no motion)
   x0, x1 = ROI_X[side]
   m = motion[:, x0:x1] if side == "left" else motion[:, x0:x1][:, ::-1]
   return np.where(m.any(axis=1), np.argmax(m, axis=1), np.nan).astype(np.float16)


def fix_static(off, motion_dist, shape, use_motion):
   # off: wall offset per frame (NaN = no wall); static phases get one constant position
   off = np.array(off, dtype=np.float64)
   final = off.copy()
   present = ~np.isnan(off)
   runs = np.flatnonzero(np.diff(np.r_[0, present.astype(int), 0]))
   n_static = 0
   for a, b in zip(runs[::2], runs[1::2]):                      # each period in which the wall is present
       values = []                                               # static phases (start, end, position)
       seg = median_filter(off[a:b], MOVE_WIN, mode="nearest")
       h = MOVE_WIN // 2
       phases, t = [], 0
       while t + MIN_STATIC <= len(seg):                         # static phase: position stays in a narrow band
           anchor = np.median(seg[t:t + MIN_STATIC])
           if np.all(np.abs(seg[t:t + MIN_STATIC] - anchor) <= STATIC_BAND):
               e = t + MIN_STATIC
               while e < len(seg) and abs(seg[e] - anchor) <= STATIC_BAND:
                   e += 1
               phases.append((a + t, a + e))
               t = e
           else:
               t += 1                                            # wall is driving
       merged = []
       for p, q in phases:
           if merged and p - merged[-1][1] < MERGE_GAP:
               merged[-1] = (merged[-1][0], q)
           else:
               merged.append((p, q))
       for p, q in merged:                                       # each static phase [p, q)
           n_static += 1
           val = np.median(off[p:q])
           # moving whiskers visible "inside" the wall => wall edge is further out
           m = np.nan_to_num(np.array(motion_dist[p + h:q - h], dtype=np.float32), nan=1e4)
           if use_motion and len(m) >= 2 * MIN_STATIC:
               diff = np.quantile(m, MOTION_Q, axis=0) - (shape + val)
               near = np.abs(diff) <= 40
               if near.sum() >= 20 and np.median(diff[near]) < -MOTION_TOL:
                   val += np.median(diff[near])
           final[p:q] = val
           values.append((p, q, val))
       # driving phases: constant speed => straight line, from/to the neighbouring static positions
       bounds = [a] + [x for p, q, _ in values for x in (p, q)] + [b]
       for k in range(0, len(bounds), 2):                       # driving segment [s0, s1)
           s0, s1 = bounds[k], bounds[k + 1]
           prev = values[k // 2 - 1] if k > 0 else None
           nxt = values[k // 2] if k // 2 < len(values) else None
           line = fit_line(off, s0, s1)
           if line is None:
               continue
           w0 = prev[0] if prev else s0
           w1 = nxt[1] if nxt else s1
           t = np.arange(w0, w1)
           x = line(t)
           if prev:                                              # still standing at the previous position: keep it
               x = np.where((x - prev[2]) * (line(s1 - 1) - prev[2]) <= 0, final[w0:w1], x)
           if nxt:                                               # already arrived at the next position
               x = np.where((x - nxt[2]) * (line(s0) - nxt[2]) <= 0, nxt[2], x)
           final[w0:w1] = x
   return final, n_static


def fit_line(off, s0, s1):
   # robust straight line through the tracked positions of a driving phase (outliers ignored)
   t = np.arange(s0, s1)
   y = off[s0:s1]
   ok = ~np.isnan(y)
   if ok.sum() < MIN_DRIVE:
       return None
   for _ in range(3):
       k, c = np.polyfit(t[ok], y[ok], 1)
       res = np.abs(y - (k * t + c))
       ok = ~np.isnan(y) & (res <= max(DRIVE_TOL, np.nanmedian(res[ok]) * 3))
       if ok.sum() < MIN_DRIVE:
           return None
   return lambda tt: k * np.asarray(tt) + c


def save_run_info(
        path, 
        video_path, 
        fps, 
        n_frames, 
        width, 
        height, 
        present, 
        shape_frames, 
        n_static, 
        processing_time
):
   lines = [
       "====================================================",
       "WALL TRACKING RUN DOCUMENTATION & PARAMETERS",
       "====================================================",
       "",
       "1. FILES",
       f"- Input video:      {video_path}",
       f"- Resolution:       {width} x {height} px at {fps:.2f} FPS, {n_frames} frames",
       f"- Processing time:  {processing_time:.1f} s",
       "- Outputs:          wall_overlay_video.mp4, wall_positions.csv, wall_edge_coordinates.csv,",
       "                    wall_profiles.npz, wall_position.png, wall_shapes.png",
       "",
       "2. PARAMETERS",
       f"- ROI: y = {ROI_Y}, left x = {ROI_X['left']}, right x = {ROI_X['right']}",
       f"- EDGE_MODE = {EDGE_MODE}, BRIGHT_TH = {BRIGHT_TH}, MIN_RUN = {MIN_RUN}",
       f"- GRAD_TH = {GRAD_TH}, STEP = {STEP}, REFINE = {REFINE}, MIN_LEVEL = {MIN_LEVEL}",
       f"- MAX_JUMP = {MAX_JUMP} px/frame, START_ROWS = {START_ROWS}, START_FRAMES = {START_FRAMES}",
       f"- SHAPE_FRAMES = {SHAPE_FRAMES}, MIN_SHIFT_ROWS = {MIN_SHIFT_ROWS}, MIN_WIDTH = {MIN_WIDTH} px",
       f"- MOVE_WIN = {MOVE_WIN}, STATIC_BAND = {STATIC_BAND} px, MIN_STATIC = {MIN_STATIC}, MERGE_GAP = {MERGE_GAP}",
       f"- MIN_DRIVE = {MIN_DRIVE}, DRIVE_TOL = {DRIVE_TOL} px",
       f"- MOTION_TH = {MOTION_TH}, MOTION_Q = {MOTION_Q}, MOTION_TOL = {MOTION_TOL}, CSV_Y_STEP = {CSV_Y_STEP}",
       "",
       "3. SUMMARY",
   ]
   for side in SIDES:
       p = np.array(present[side])
       lines.append(f"- {side:5s} wall present: {p.sum()} frames ({100 * p.mean():.1f} %), "
                    f"static phases: {n_static[side]}, shape from {shape_frames[side]} clear frames")
   lines += [
       "",
       "4. PIPELINE",
       "Pass 1 (tracking):",
       "1) Per row, edge mode 'bright' (right wall): inner end of the first bright band (>= BRIGHT_TH)",
       "   seen from the outer image border. Edge mode 'gradient' (left, dark wall):",
       "   strongest brightness step close behind the first strong step seen from the border",
       "2) A wall starts when its edge is found in >= START_ROWS of rows for START_FRAMES frames",
       "3) Each wall has its own fixed shape = median of its first SHAPE_FRAMES clear frames (rigid wall);",
       "   per frame only its offset is shifted (median of rows that agree within MAX_JUMP)",
       "4) Moving pixels (whiskers) are recorded per frame and row",
       "Post-processing:",
       "5) Walls only move while driving in/out: phases in which the (median filtered) position stays",
       "   within +-STATIC_BAND px for >= MIN_STATIC frames get one constant position (median of pass 1)",
       "   (static phases less than MERGE_GAP frames apart are merged)",
       "   Driving phases (constant speed): robust straight line through the pass 1 positions,",
       "   continued until it reaches the neighbouring static position",
       "6) Gradient-mode walls (dark, blurry edge): if moving whiskers are visible 'inside' the wall",
       "   in a static phase, the edge is moved out",
       "   to where whisker motion starts (MOTION_Q quantile, calibrated on the bright right wall)",
       "Pass 2: overlay video, CSVs, npz and plots with the final wall positions",
       "Touch: left x_tip <= wall_x(y_tip) + tolerance, right x_tip >= wall_x(y_tip) - tolerance",
       "====================================================",
   ]
   with open(path, "w", encoding="utf-8") as f:
       f.write("\n".join(lines) + "\n")


input_videos = [args.video] if args.video else sorted(glob.glob(os.path.join(args.input_folder, "*.mp4")))

for video_path in input_videos:
   t_start = time.perf_counter()
   base_name = os.path.splitext(os.path.basename(video_path))[0]
   run_folder = os.path.join(args.output_folder, base_name)
   os.makedirs(run_folder, exist_ok=True)

   # ---------- Pass 1: track walls + record whisker motion ----------
   cap = cv2.VideoCapture(video_path)
   fps = cap.get(cv2.CAP_PROP_FPS)
   width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
   height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

   shape = {s: None for s in SIDES}                        # wall shape per side (distance from border per row, median = 0)
   shape_buf = {s: [] for s in SIDES}                      # clear detections used for the shape
   offset = {s: None for s in SIDES}                       # median distance of each wall from its image border
   clear_count = {s: 0 for s in SIDES}
   clear_edges = {s: deque(maxlen=START_FRAMES) for s in SIDES}   # last clear detections (for the start)
   offsets = {s: [] for s in SIDES}                        # offset per frame (NaN = no wall)
   motion_dist = {s: [] for s in SIDES}                    # first moving pixel per frame and row
   prev = None

   while True:
       ret, frame = cap.read()
       if not ret:
           break
       gray = cv2.GaussianBlur(cv2.cvtColor(frame[ROI_Y[0]:ROI_Y[1]], cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.int16)
       motion = np.abs(gray - prev) > MOTION_TH if prev is not None else np.zeros(gray.shape, bool)
       prev = gray
       for side in SIDES:
           d, rows_ok = detect_edge(frame, side)
           o, sh = offset[side], shape[side]
           clear = rows_ok >= START_ROWS and np.nanmedian(d) >= MIN_WIDTH

           diff = d - (sh + o) if o is not None else np.full_like(d, np.nan)
           agree = np.abs(diff) <= MAX_JUMP                # rows fitting the known wall (NaN -> False)
           if agree.mean() >= MIN_SHIFT_ROWS:
               o = o + np.median(diff[agree])              # rigid wall: only shift it
               clear_count[side] = 0
               if clear and agree.mean() >= START_ROWS and len(shape_buf[side]) < SHAPE_FRAMES:
                   shape_buf[side].append(d - np.nanmedian(d))         # refine shape with clear, matching frames
                   shape[side] = np.nanmedian(np.array(shape_buf[side]), axis=0)
           else:                                           # no wall yet / wall lost: (re)start from a clear edge
               clear_count[side] = clear_count[side] + 1 if clear else 0
               clear_edges[side].append(d - np.nanmedian(d) if clear else None)
               if clear_count[side] >= START_FRAMES:
                   if sh is None:                          # first appearance: shape = median of the clear frames
                       shape_buf[side] = list(clear_edges[side])
                       sh = shape[side] = np.nanmedian(np.array(shape_buf[side]), axis=0)
                   if np.any(~np.isnan(d - sh)):
                       o = np.nanmedian(d - sh)
           if o is not None and o < MIN_WIDTH:
               o = None                                    # wall has left the image
           offset[side] = o
           offsets[side].append(np.nan if o is None else o)
           motion_dist[side].append(first_motion(motion, side))
   cap.release()

   # ---------- Post-processing: fixed wall position in static phases ----------
   final, n_static = {}, {}
   for side in SIDES:
       if shape[side] is None:
           final[side], n_static[side] = np.full(len(offsets[side]), np.nan), 0
       else:
           final[side], n_static[side] = fix_static(offsets[side], motion_dist[side], shape[side],
                                                    use_motion=EDGE_MODE[side] == "gradient")

   # ---------- Pass 2: write video, CSVs, npz, plots ----------
   cap = cv2.VideoCapture(video_path)
   out = cv2.VideoWriter(os.path.join(run_folder, "wall_overlay_video.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
   f_pos = open(os.path.join(run_folder, "wall_positions.csv"), "w", newline="", encoding="utf-8")
   f_edge = open(os.path.join(run_folder, "wall_edge_coordinates.csv"), "w", newline="", encoding="utf-8")
   w_pos, w_edge = csv.writer(f_pos), csv.writer(f_edge)
   w_pos.writerow(["frame", "side", "present", "x_inner", "y_inner", "x_median"])
   w_edge.writerow(["frame", "side", "y", "x"])
   edges = {s: [] for s in SIDES}                          # global x per frame and row (NaN = no wall)
   x_inner = {s: [] for s in SIDES}
   present = {s: [] for s in SIDES}

   for frame_idx in range(len(offsets["left"])):
       ret, frame = cap.read()
       if not ret:
           break
       for side in SIDES:
           o = final[side][frame_idx]
           x = to_x(shape[side] + o, side) if not np.isnan(o) else np.full(len(YS), np.nan)
           ok = ~np.isnan(x)
           edges[side].append(x)
           present[side].append(bool(ok.any()))
           if ok.any():
               i_in = np.nanargmax(x) if side == "left" else np.nanargmin(x)   # point closest to the mouse
               x_inner[side].append(x[i_in])
               w_pos.writerow([frame_idx, side, 1, f"{x[i_in]:.1f}", YS[i_in], f"{np.nanmedian(x):.1f}"])
               for y, xv in zip(YS[ok][::CSV_Y_STEP], x[ok][::CSV_Y_STEP]):
                   w_edge.writerow([frame_idx, side, y, f"{xv:.1f}"])
               pts = np.column_stack([x[ok], YS[ok]]).round().astype(np.int32)
               cv2.polylines(frame, [pts], isClosed=False, color=LINE_COLOR, thickness=2)
           else:
               x_inner[side].append(np.nan)
               w_pos.writerow([frame_idx, side, 0, "", "", ""])
       out.write(frame)

   cap.release()
   out.release()
   f_pos.close()
   f_edge.close()

   # full resolution edge: x = left[frame, y - ROI_Y[0]]
   np.savez_compressed(os.path.join(run_folder, "wall_profiles.npz"),
                       left=np.array(edges["left"], dtype=np.float32),
                       right=np.array(edges["right"], dtype=np.float32),
                       y=YS)
   save_plot(os.path.join(run_folder, "wall_position.png"), x_inner, width, base_name)
   save_run_info(os.path.join(run_folder, "run_info.txt"), video_path, fps, len(edges["left"]), width, height,
                 present, {s: len(shape_buf[s]) for s in SIDES}, n_static, time.perf_counter() - t_start)
   print(f"Done: {run_folder}")