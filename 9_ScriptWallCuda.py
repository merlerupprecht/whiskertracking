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
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--cpu", action="store_true")
parser.add_argument("--no_video", action="store_true")
args = parser.parse_args()

if args.cpu:
   xp, ndi_gpu, BACKEND = np, None, "CPU (numpy/scipy)"
else:
   try:
       import cupy as xp
       import cupyx.scipy.ndimage as ndi_gpu
       xp.zeros(1).sum()                                  
       BACKEND = f"CUDA (CuPy {xp.__version__}, {xp.cuda.runtime.getDeviceProperties(0)['name'].decode()})"
   except Exception as e:
       print(f"CUDA not available ({type(e).__name__}: {e}) -> running on the CPU")
       xp, ndi_gpu, BACKEND = np, None, "CPU (numpy/scipy)"
if ndi_gpu is None:
   import scipy.ndimage as ndi_gpu
print(f"Backend: {BACKEND}")


def to_cpu(a):
   return a.get() if hasattr(a, "get") else a

# ROI
ROI_Y = (240, 820)
ROI_X = {"left": (0, 600), "right": (840, 1440)}

# Parameters
EDGE_MODE = {"left": "gradient", "right": "bright"}   
BRIGHT_TH = 55    
MIN_RUN = 15      # min width of bright wall band per row (px)
GRAD_TH = 12      # min brightness step (gamma image) that counts as wall edge
STEP = 6          # 2*STEP px = brightness step
REFINE = 30       # edge = strongest step within Refine px after the first strong step
MIN_LEVEL = 8     # min brightness inside wall (rejects empty black background)
MAX_JUMP = 20     
START_ROWS = 0.85 
START_FRAMES = 10 
SHAPE_FRAMES = 300 # wall shape = median of first 300 clear frames of the wall
MIN_SHIFT_ROWS = 0.2  # move wall if >= 20 % of rows agree
MIN_WIDTH = 50   
MOVE_WIN = 51     # median filter (frames) on the tracked position before finding static phases
STATIC_BAND = 30  # static phase: position stays within +-STATIC_BAND px (driving walls leave this band within a few frames)
MIN_STATIC = 100  # static phase must last >= 100 frames -> fixed position
MIN_DRIVE = 20    # driving phase: straight line (constant speed) if >= 20 frames are tracked
DRIVE_TOL = 10    # +/- 10 px from the line are ignored for the fit ("noise")
MERGE_GAP = 20   
MOTION_TH = 6     # pixel counts as moving if it changes > 6 brightness levels between frames
MOTION_Q = 0.002  
MOTION_TOL = 2    # correct the static edge if moving whiskers reach > 2 px into the wall
CSV_Y_STEP = 5    
LINE_COLOR = (0, 255, 255)

GAMMA = (np.sqrt(np.arange(256) / 255.0) * 255).astype(np.uint8)   
KERNEL = np.ones((11, 3), np.uint8)                                 
SIDES = ("left", "right")
YS = np.arange(*ROI_Y)


def remove_outliers(d):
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
   seg = np.interp(y[lo:hi + 1], y[ok], d[ok])            
   out = np.full_like(d, np.nan)
   out[lo:hi + 1] = gaussian_filter1d(median_filter(seg, 15, mode="nearest"), 3, mode="nearest")
   return out


K5 = cv2.getGaussianKernel(5, 0).ravel()          
K3 = cv2.getGaussianKernel(3, 0).ravel()           
KX2 = cv2.getGaussianKernel(13, 2).ravel()      
KY4 = cv2.getGaussianKernel(25, 4).ravel()        
ELLIPSE7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)).astype(bool)
GAMMA_X = xp.asarray(GAMMA)

def gray_u8(bgr):
   b, g, r = (bgr[..., k].astype(xp.int32) for k in range(3))
   return ((b * 1868 + g * 9617 + r * 4899 + 8192) >> 14).astype(xp.uint8)

GPU = xp is not np

def per_frame(fn, img):
   return np.stack([fn(np.ascontiguousarray(im)) for im in img])

def gauss(img, kx, ky):
   if not GPU:
       kxa, kya = np.asarray(kx, np.float64), np.asarray(ky, np.float64)
       return per_frame(lambda im: cv2.sepFilter2D(im, -1, kxa, kya, borderType=cv2.BORDER_REFLECT_101), img).astype(np.float32)
   f = img.astype(xp.float32)
   f = ndi_gpu.correlate1d(f, xp.asarray(kx, dtype=xp.float32), axis=-1, mode="mirror")
   f = ndi_gpu.correlate1d(f, xp.asarray(ky, dtype=xp.float32), axis=-2, mode="mirror")
   return xp.clip(xp.floor(f + 0.5), 0, 255)

def opening(img, size=None, footprint=None):
   if not GPU:
       k = (np.ones(size[1:], np.uint8) if footprint is None else np.asarray(footprint[0], np.uint8))
       return per_frame(lambda im: cv2.morphologyEx(im, cv2.MORPH_OPEN, k), img)
   kw = dict(size=size) if footprint is None else dict(footprint=footprint)
   return ndi_gpu.maximum_filter(ndi_gpu.minimum_filter(img, mode="nearest", **kw), mode="nearest", **kw)

def closing(img, size):
   if not GPU:
       k = np.ones(size[1:], np.uint8)
       return per_frame(lambda im: cv2.morphologyEx(im, cv2.MORPH_CLOSE, k), img)
   return ndi_gpu.minimum_filter(ndi_gpu.maximum_filter(img, size=size, mode="nearest"), size=size, mode="nearest")

def bright_edge_batch(raw):
   m = (gauss(raw, K5, K5) >= BRIGHT_TH).astype(xp.uint8)
   m = opening(m, footprint=xp.asarray(ELLIPSE7)[None])                      
   m = opening(m, size=(1, 1, MIN_RUN)) > 0                                   
   has = m.any(axis=2)
   start = xp.argmax(m, axis=2)
   m = m | (xp.arange(m.shape[2])[None, None, :] < start[:, :, None])        
   end = xp.where(m.all(axis=2), m.shape[2], xp.argmax(~m, axis=2))
   return xp.where(has, end - 1, xp.nan).astype(xp.float32)

def gradient_edge_batch(raw, mirror):
   g = GAMMA_X[raw]
   g = opening(g, size=(1, 11, 3))
   g = closing(g, size=(1, 11, 3))
   g = (gauss(g, KX2, KY4) if GPU else per_frame(lambda im: cv2.GaussianBlur(im, (0, 0), sigmaX=2, sigmaY=4), g)).astype(xp.float32)
   if GPU:
       level = ndi_gpu.uniform_filter(raw.astype(xp.float32), size=(1, 9, 30), mode="mirror")   
       level = xp.floor(level + 0.5)
   else:
       level = per_frame(lambda im: cv2.blur(im, (30, 9)), raw).astype(np.float32)
   if mirror:                                                                
       g, level = g[:, :, ::-1], level[:, :, ::-1]
   grad = xp.abs(g[:, :, 2 * STEP:] - g[:, :, :-2 * STEP])
   hit = grad > GRAD_TH
   first = xp.argmax(hit, axis=2)                                            
   win = xp.clip(first[:, :, None] + xp.arange(REFINE)[None, None, :], 0, grad.shape[2] - 1)
   best = xp.argmax(xp.take_along_axis(grad, win, axis=2), axis=2)
   dist = xp.take_along_axis(win, best[:, :, None], axis=2)[:, :, 0] + STEP
   inside = xp.take_along_axis(level, xp.clip(dist - 20, 0, None)[:, :, None], axis=2)[:, :, 0]
   return xp.where(hit.any(axis=2) & (inside > MIN_LEVEL), dist, xp.nan).astype(xp.float32)

def detect_edges_batch(frames_gpu, side):
   x0, x1 = ROI_X[side]
   raw = gray_u8(frames_gpu[:, :, x0:x1])
   if EDGE_MODE[side] == "bright":
       d = bright_edge_batch(raw if side == "left" else raw[:, :, ::-1])
   else:
       d = gradient_edge_batch(raw, mirror=side == "right")
   return to_cpu(d)

def finish_edge(d):
   d = remove_outliers(d)
   return smooth(d), np.mean(~np.isnan(d))

def motion_batch(frames_gpu, prev_gray):
   gray = gauss(gray_u8(frames_gpu), K3, K3).astype(xp.int16)
   prevs = xp.concatenate([gray[:1] if prev_gray is None else prev_gray[None], gray[:-1]], axis=0)
   motion = xp.abs(gray - prevs) > MOTION_TH
   if prev_gray is None:
       motion[0] = False
   out = {}
   for side in SIDES:
       x0, x1 = ROI_X[side]
       m = motion[:, :, x0:x1] if side == "left" else motion[:, :, x0:x1][:, :, ::-1]
       out[side] = to_cpu(xp.where(m.any(axis=2), xp.argmax(m, axis=2), xp.nan).astype(xp.float16))
   return out, gray[-1]

def to_x(d, side):
   x0, x1 = ROI_X[side]
   return x0 + d if side == "left" else x1 - 1 - d

def fix_static(off, motion_dist, shape, use_motion):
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
           m = np.nan_to_num(np.array(motion_dist[p + h:q - h], dtype=np.float32), nan=1e4)
           if use_motion and len(m) >= 2 * MIN_STATIC:
               diff = np.quantile(m, MOTION_Q, axis=0) - (shape + val)
               near = np.abs(diff) <= 40
               if near.sum() >= 20 and np.median(diff[near]) < -MOTION_TOL:
                   val += np.median(diff[near])
           final[p:q] = val
           values.append((p, q, val))
       bounds = [a] + [x for p, q, _ in values for x in (p, q)] + [b]
       for k in range(0, len(bounds), 2):                       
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
           if prev:                                             
               x = np.where((x - prev[2]) * (line(s1 - 1) - prev[2]) <= 0, final[w0:w1], x)
           if nxt:                                              
               x = np.where((x - nxt[2]) * (line(s0) - nxt[2]) <= 0, nxt[2], x)
           final[w0:w1] = x
   return final, n_static

def fit_line(off, s0, s1):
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

def save_run_info(path, video_path, fps, n_frames, width, height, present, shape_frames, n_static, processing_time):
   lines = [
       "====================================================",
       "WALL TRACKING RUN DOCUMENTATION & PARAMETERS",
       "====================================================",
       "",
       "1. FILES",
       f"- Input video:      {video_path}",
       f"- Resolution:       {width} x {height} px at {fps:.2f} FPS, {n_frames} frames",
       f"- Processing time:  {processing_time:.1f} s",
       "- Outputs:"
       "      * Overlay video: wall_overlay_video.mp4"
       "      * Wall positions per frame (median): wall_positions.csv"
       "      * Edge coordinates: wall_edge_coordinates.csv, wall_profiles.npz"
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
       lines.append(
           f"- {side:5s} wall present: {p.sum()} frames ({100 * p.mean():.1f} %), "f"static phases: {n_static[side]}, shape from {shape_frames[side]} clear frames")
   lines += [
       "",
       "4. PIPELINE",
       "1) Per row, edge mode 'bright' (right wall): inner end of the first bright band (>= BRIGHT_TH)",
       "   seen from the outer image border. Edge mode 'gradient' (left, dark wall):",
       "   strongest brightness step close behind the first strong step seen from the border",
       "2) Wall starts when its edge is found in >= START_ROWS of rows for START_FRAMES frames",
       "3) Each wall has a fixed shape = median of its first SHAPE_FRAMES clear frames;",
       "   per frame only its offset is shifted (median of rows that agree within MAX_JUMP)",
       "4) Moving pixels (e.g. whiskers) are recorded per frame and row",
       "5) Walls only move while driving in/out: phases in which the position stays",
       "   within +-STATIC_BAND px for >= MIN_STATIC frames get one constant position",
       "   Driving phases (constant speed): robust straight line through the positions,",
       "   continued until it reaches the neighbouring static position",
       "6) Gradient-mode walls (dark, blurry edge): if moving whiskers are visible 'inside' the wall",
       "   in a static phase, the edge is moved out",
       "   to where whisker motion starts (MOTION_Q quantile, calibrated on the bright right wall)",
       "7) Overlay video, CSVs and npz with the final wall positions",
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


   cap = cv2.VideoCapture(video_path)
   fps = cap.get(cv2.CAP_PROP_FPS)
   width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
   height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

   shape = {s: None for s in SIDES}                        # wall shape per side
   shape_buf = {s: [] for s in SIDES}                      
   offset = {s: None for s in SIDES}                       # median distance of each wall from its image border
   clear_count = {s: 0 for s in SIDES}
   clear_edges = {s: deque(maxlen=START_FRAMES) for s in SIDES}   # last clear detections
   offsets = {s: [] for s in SIDES}                        
   motion_dist = {s: [] for s in SIDES}                    # first moving pixel per frame and row
   prev_gray = None

   def track(side, d, rows_ok):
       o, sh = offset[side], shape[side]
       clear = rows_ok >= START_ROWS and np.nanmedian(d) >= MIN_WIDTH
       diff = d - (sh + o) if o is not None else np.full_like(d, np.nan)
       agree = np.abs(diff) <= MAX_JUMP                   
       if agree.mean() >= MIN_SHIFT_ROWS:
           o = o + np.median(diff[agree])                  
           clear_count[side] = 0
           if clear and agree.mean() >= START_ROWS and len(shape_buf[side]) < SHAPE_FRAMES:
               shape_buf[side].append(d - np.nanmedian(d))             
               shape[side] = np.nanmedian(np.array(shape_buf[side]), axis=0)
       else:                                               
           clear_count[side] = clear_count[side] + 1 if clear else 0
           clear_edges[side].append(d - np.nanmedian(d) if clear else None)
           if clear_count[side] >= START_FRAMES:
               if sh is None:                            
                   shape_buf[side] = list(clear_edges[side])
                   sh = shape[side] = np.nanmedian(np.array(shape_buf[side]), axis=0)
               if np.any(~np.isnan(d - sh)):
                   o = np.nanmedian(d - sh)
       if o is not None and o < MIN_WIDTH:
           o = None                                      
       offset[side] = o
       offsets[side].append(np.nan if o is None else o)

   done = False
   while not done:
       batch = []
       while len(batch) < args.batch:                  
           ret, frame = cap.read()
           if not ret:
               done = True
               break
           batch.append(frame[ROI_Y[0]:ROI_Y[1]])
       if not batch:
           break
       frames_gpu = xp.asarray(np.stack(batch))           
       mdist, prev_gray = motion_batch(frames_gpu, prev_gray)
       raw_d = {side: detect_edges_batch(frames_gpu, side) for side in SIDES}
       for k in range(len(batch)):                         
           for side in SIDES:
               d, rows_ok = finish_edge(raw_d[side][k])
               track(side, d, rows_ok)
               motion_dist[side].append(mdist[side][k])
   cap.release()


   final, n_static = {}, {}
   for side in SIDES:
       if shape[side] is None:
           final[side], n_static[side] = np.full(len(offsets[side]), np.nan), 0
       else:
           final[side], n_static[side] = fix_static(offsets[side], motion_dist[side], shape[side], use_motion=EDGE_MODE[side] == "gradient")


   cap = cv2.VideoCapture(video_path)
   out = None if args.no_video else cv2.VideoWriter(os.path.join(run_folder, "wall_overlay_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
   f_pos = open(os.path.join(run_folder, "wall_positions.csv"), "w", newline="", encoding="utf-8")
   f_edge = open(os.path.join(run_folder, "wall_edge_coordinates.csv"), "w", newline="", encoding="utf-8")
   w_pos, w_edge = csv.writer(f_pos), csv.writer(f_edge)
   w_pos.writerow(["frame", "side", "present", "x_inner", "y_inner", "x_median"])
   w_edge.writerow(["frame", "side", "y", "x"])
   edges = {s: [] for s in SIDES}                          
   x_inner = {s: [] for s in SIDES}
   present = {s: [] for s in SIDES}

   for frame_idx in range(len(offsets["left"])):
       if out is not None:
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
               if out is not None:
                   pts = np.column_stack([x[ok], YS[ok]]).round().astype(np.int32)
                   cv2.polylines(frame, [pts], isClosed=False, color=LINE_COLOR, thickness=2)
           else:
               x_inner[side].append(np.nan)
               w_pos.writerow([frame_idx, side, 0, "", "", ""])
       if out is not None:
           out.write(frame)

   cap.release()
   if out is not None:
       out.release()
   f_pos.close()
   f_edge.close()

   np.savez_compressed(os.path.join(run_folder, "wall_profiles.npz"), left=np.array(edges["left"], dtype=np.float32), right=np.array(edges["right"], dtype=np.float32), y=YS)
   save_run_info(os.path.join(run_folder, "run_info.txt"), video_path, fps, len(edges["left"]), width, height, present, {s: len(shape_buf[s]) for s in SIDES}, n_static, time.perf_counter() - t_start)
   print(f"Done: {run_folder}")