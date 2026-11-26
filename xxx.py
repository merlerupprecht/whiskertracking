import os
import glob
import argparse
import cv2
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d

parser = argparse.ArgumentParser()
parser.add_argument("--video", type=str, default=None)
parser.add_argument("--input_folder", type=str, default="Data/Input_Cut")
parser.add_argument("--output_folder", type=str, default="Data/Output_Walls")
args = parser.parse_args()
os.makedirs(args.output_folder, exist_ok=True)

# ROI (walls enter from the outer image border)
ROI_Y = (240, 820)
ROI_X = {"left": (0, 600), "right": (840, 1440)}

# Parameters
GRAD_TH = 12      # min. brightness step (gamma image) that counts as wall edge
STEP = 6          # brightness step is measured over 2*STEP px
REFINE = 20       # edge = strongest step within REFINE px after the first strong step
MIN_LEVEL = 8     # min. brightness just inside the wall (rejects empty black background)
MAX_JUMP = 20     # max. edge movement per frame (px); larger jumps = detection error -> keep old edge
START_ROWS = 0.85 # clear edge: found consistently in >= 85 % of rows (rejects background structures)
START_FRAMES = 10 # new/lost wall: (re)start from clear edge seen in this many frames in a row
MIN_SHIFT_ROWS = 0.2  # move wall if >= 20 % of rows agree with it (within MAX_JUMP), otherwise keep it
MIN_WIDTH = 70    # wall is present if its edge is at least this far from the image border (px)
LINE_COLOR = (0, 255, 255)

GAMMA = (np.sqrt(np.arange(256) / 255.0) * 255).astype(np.uint8)   # brightens dark walls
KERNEL = np.ones((11, 3), np.uint8)                                 # removes thin whiskers


def remove_outliers(d):
   # d: distance of wall edge from image border per row (NaN = no edge)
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


def detect_edge(frame, side):
   x0, x1 = ROI_X[side]
   raw = cv2.cvtColor(frame[ROI_Y[0]:ROI_Y[1], x0:x1], cv2.COLOR_BGR2GRAY)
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
   dist = win[np.arange(len(first)), np.argmax(np.take_along_axis(grad, win, axis=1), axis=1)] + STEP   # strongest step close behind
   inside = level[np.arange(len(dist)), np.clip(dist - 20, 0, None)]
   d = np.where(hit.any(axis=1) & (inside > MIN_LEVEL), dist, np.nan).astype(np.float32)
   d = remove_outliers(d)
   return smooth(d), np.mean(~np.isnan(d))                 # edge per row, fraction of rows with consistent edge


def to_x(d, side):
   x0, x1 = ROI_X[side]
   return x0 + d if side == "left" else x1 - 1 - d


input_videos = [args.video] if args.video else sorted(glob.glob(os.path.join(args.input_folder, "*.mp4")))

for video_path in input_videos:
   base_name = os.path.splitext(os.path.basename(video_path))[0]
   cap = cv2.VideoCapture(video_path)
   fps = cap.get(cv2.CAP_PROP_FPS)
   width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
   height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
   out = cv2.VideoWriter(os.path.join(args.output_folder, f"{base_name}_walls.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

   state = {"left": None, "right": None}                   # current wall edge per side
   clear_count = {"left": 0, "right": 0}
   edges = {"left": [], "right": []}                       # global x per frame and row (NaN = no wall)

   while True:
       ret, frame = cap.read()
       if not ret:
           break
       for side in ("left", "right"):
           d, rows_ok = detect_edge(frame, side)
           s = state[side]
           clear = rows_ok >= START_ROWS and np.nanmedian(d) >= MIN_WIDTH
           agree = np.abs(d - s) <= MAX_JUMP if s is not None else np.zeros(len(d), bool)   # rows fitting the known wall
           if agree.mean() >= MIN_SHIFT_ROWS:
               s = s + np.median((d - s)[agree])           # rigid wall: shape stays, only shift it
               clear_count[side] = 0
           else:                                           # no wall yet / wall lost: (re)start from a clear edge
               clear_count[side] = clear_count[side] + 1 if clear else 0
               if clear_count[side] >= START_FRAMES:
                   s = d
           if s is not None and (np.all(np.isnan(s)) or np.nanmedian(s) < MIN_WIDTH):
               s = None                                    # wall has left the image
           state[side] = s

           present = s is not None
           x = to_x(s, side) if present else np.full(ROI_Y[1] - ROI_Y[0], np.nan)
           edges[side].append(x)

           if present:
               ok = ~np.isnan(x)
               pts = np.column_stack([x[ok], np.arange(*ROI_Y)[ok]]).round().astype(np.int32)
               cv2.polylines(frame, [pts], isClosed=False, color=LINE_COLOR, thickness=2)
       out.write(frame)

   cap.release()
   out.release()

   # wall edge: x = left[frame, y - ROI_Y[0]]
   np.savez_compressed(os.path.join(args.output_folder, f"{base_name}_walls.npz"),
                       left=np.array(edges["left"], dtype=np.float32),
                       right=np.array(edges["right"], dtype=np.float32),
                       y=np.arange(*ROI_Y))
   print(f"Done: {base_name}")