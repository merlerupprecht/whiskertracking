import os
import glob
import time
import cv2
import csv
import shutil
import subprocess
import argparse
from collections import deque
from scipy.ndimage import gaussian_filter1d
from scipy.signal import welch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# check cuda device
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")
DEVICE = torch.device("cuda")
print(f"Using GPU: {torch.cuda.get_device_name(0)}")

# Arguments
parser = argparse.ArgumentParser()
parser.add_argument("-th", "--motion_threshold", type=int, default=6)
parser.add_argument("-gap", "--max_gap", type=int, default=20)
parser.add_argument("-im", "--inner_margin", type=int, default=25)
parser.add_argument("--max_component_thickness", type=float, default=15.0)
parser.add_argument("--min_aspect_ratio", type=float, default=1.5)
parser.add_argument("--input_folder", type=str, default="Data")
parser.add_argument("--output_folder", type=str, default="Data/Output_Cut")
parser.add_argument("--video", type=str, default=None)
parser.add_argument("--num_threads", type=int, default=0)
parser.add_argument("--bin_size", type=int, default=10)
parser.add_argument("--min_hits", type=int, default=100)

args = parser.parse_args()
MOTION_THRESHOLD = args.motion_threshold
MAX_GAP = args.max_gap
INNER_MARGIN = args.inner_margin
MAX_COMPONENT_THICKNESS = args.max_component_thickness
MIN_ASPECT_RATIO = args.min_aspect_ratio
input_folder = args.input_folder
output_folder = args.output_folder
os.makedirs(output_folder, exist_ok=True)

if args.num_threads > 0:
    cv2.setNumThreads(args.num_threads)

# ROI
ROI_LEFT_Y = (240, 820)
ROI_LEFT_X = (0, 360)
ROI_RIGHT_Y = (240, 820)
ROI_RIGHT_X = (1080, 1440)

OVERLAY_COLOR = (0, 0, 255)   
LINE_COLOR = (255, 0, 0)  
MAX_WHITE_RATIO = 0.04

# 3x3 gaussian kernel (cuda)
_g_kernel_1d = torch.tensor([1., 2., 1.], device=DEVICE)
GAUSS_KERNEL = (_g_kernel_1d[:, None] * _g_kernel_1d[None, :]).view(1, 1, 3, 3) / 16.0


# Accelerated video writer
class FastGPUVideoWriter:
    def __init__(self, output_path, fps, width, height):
        self.output_path = output_path
        self.mode = "opencv"
        self.proc = None
        self.cv_writer = None

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            test_nvenc = subprocess.run(
               [ffmpeg_bin, "-v", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1",
               "-c:v", "h264_nvenc", "-f", "null", "-"],
               capture_output = True  
            )
            if test_nvenc.returncode == 0:
                 codec_args =["-c:v", "h264_nvenc", "-preset", "fast", "-cq", "20"]
                 self.mode = "nvenc"
            else:
                 codec_args =["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20"]
                 self.mode = "ffmpeg_cpu"  

            cmd = [
                 "ffmpeg",
                 "-y",
                  "-loglevel", "error",
                  "-f", "rawvideo",
                  "-vcodec", "rawvideo",
                  "-pix_fmt", "bgr24",
                  "-s", f"{width}x{height}",
                  "-r", f"{fps}",
                  "-i", "-",
                  *codec_args,
                 "-pix_fmt", "yuv420p",
                  output_path
            ]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
             fourcc = cv2.VideoWriter_fourcc(*'mp4v')
             self.cv_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    @property
    def use_nvenc(self):
        return self.mode == "nvenc" 

    def write(self, frame):
        if self.proc is not None:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv_writer.write(frame)

    def release(self):
        if self.proc is not None:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait()
        elif self.cv_writer is not None:
            self.cv_writer.release()


# Image processing functions

def get_enhanced_gray_gpu(crop_bgr_gpu):
    b, g, r = crop_bgr_gpu[..., 0], crop_bgr_gpu[..., 1], crop_bgr_gpu[..., 2]
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    gray_4d = gray.unsqueeze(0).unsqueeze(0)
    local_mean = F.avg_pool2d(F.pad(gray_4d, (16, 16, 16, 16), mode='reflect'), kernel_size=33, stride=1)
    enhanced = torch.clamp((gray_4d - local_mean) * 2.0 + gray_4d, 0, 255)
    blurred = F.conv2d(F.pad(enhanced, (1, 1, 1, 1), mode='reflect'), GAUSS_KERNEL)
    return blurred.squeeze(0).squeeze(0)

def get_motion_mask_gpu(prev_gray_gpu, curr_gray_gpu):
    diff = torch.abs(curr_gray_gpu - prev_gray_gpu)
    return (diff > MOTION_THRESHOLD).to(torch.uint8) * 255

def get_white_pixel_ratio(mask):
    return np.count_nonzero(mask) / mask.size

def get_outer_tip_envelope(mask_gpu, side="left", max_gap=5, inner_margin=35):
    h, w = mask_gpu.shape
    kw = max_gap * 2 + 1
    m = (mask_gpu > 0).float().unsqueeze(0).unsqueeze(0)
    dilated = F.max_pool2d(F.pad(m, (max_gap, max_gap, 1, 1), mode='constant', value=0), kernel_size=(3, kw), stride=1)
    eroded = -F.max_pool2d(F.pad(-dilated, (max_gap, max_gap, 1, 1), mode='constant', value=-1), kernel_size=(3, kw), stride=1)
    
    bridged = (eroded.squeeze().cpu().numpy() > 0.5).astype(np.uint8) * 255
    mask = mask_gpu.cpu().numpy()

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    tips = []
    clean_mask = np.zeros_like(mask)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] < 10:
            continue           
        w_comp = stats[label_id, cv2.CC_STAT_WIDTH]
        h_comp = stats[label_id, cv2.CC_STAT_HEIGHT]
        area = stats[label_id, cv2.CC_STAT_AREA]
        if (area / max(w_comp, 1)) > MAX_COMPONENT_THICKNESS:
            continue
        if w_comp < h_comp * MIN_ASPECT_RATIO:
            continue
        ys, xs = np.where(labels == label_id)       
        if side == "left":
            if np.max(xs) >= (w - inner_margin):
                comp = (labels == label_id) & (mask > 0)
                clean_mask[comp] = 255
                real_ys, real_xs = np.where(comp)
                if len(real_xs) > 0:
                    idx = np.argmin(real_xs)
                    tips.append((real_xs[idx], real_ys[idx]))
        else:
            if np.min(xs) <= inner_margin:
                comp = (labels == label_id) & (mask > 0)
                clean_mask[comp] = 255
                real_ys, real_xs = np.where(comp)
                if len(real_xs) > 0:
                    idx = np.argmax(real_xs)
                    tips.append((real_xs[idx], real_ys[idx]))                   
    if len(tips) < 2:
        return None, clean_mask, tips     
    tips.sort(key=lambda p: p[1])   
    hull = []
    for p in tips:
        while len(hull) >= 2:
            p1 = hull[-2]
            p2 = hull[-1]
            cross = (p2[0] - p1[0]) * (p[1] - p1[1]) - (p2[1] - p1[1]) * (p[0] - p1[0])
            if (side == "left" and cross >= 0) or (side == "right" and cross <= 0):
                hull.pop()
            else:
                break
        hull.append(p)       
    return np.array(hull, dtype=np.int32), clean_mask, tips

def smooth_hull_scipy(line_history, sigma_y=2.0):
    valid = [ln for ln in line_history if ln is not None and len(ln) >= 2]
    if not valid:
        return None
    if len(valid) == 1:
        pts = valid[0].astype(np.float32)
    else:
        y_min = max(int(ln[:, 1].min()) for ln in valid)
        y_max = min(int(ln[:, 1].max()) for ln in valid)

        if (y_max - y_min) < 5:
            pts = valid[-1].astype(np.float32)
        else:
            y_grid = np.linspace(y_min, y_max, num=30)
            xs = []
            for ln in valid:
                order = np.argsort(ln[:, 1])
                xs.append(np.interp(y_grid, ln[order, 1], ln[order, 0]))
            pts = np.column_stack([np.mean(xs, axis=0), y_grid])
    if len(pts) >= 3:
        pts[:, 0] = gaussian_filter1d(pts[:, 0], sigma=sigma_y, mode="nearest")

    return np.round(pts).astype(np.int32)

# Score (quality control)

def side_signal(df, side, n_frames):
    d = df[(df.side == side) & (df.frame < n_frames)]
    sig = np.full(n_frames, np.nan)
    if d.empty:
        return sig
    agg = d.groupby("frame")["x_global"].min() if side == "left" else d.groupby("frame")["x_global"].max()
    sig[agg.index.values] = agg.values
    return sig

def interp_nan(sig):
    idx = np.arange(len(sig))
    ok = ~np.isnan(sig)
    if ok.sum() < 15:
        return None
    return np.interp(idx, idx[ok], sig[ok])

def score_side(df, side, n_frames, fps, band=(5, 25), n_expected=(2, 10)):
    d = df[df.side == side]
    frames_with = d.groupby("frame").size()
    # Detection rate
    detect = len(frames_with) / max(n_frames, 1)
    # Plausible tips count
    count_ok = ((frames_with >= n_expected[0]) & (frames_with <= n_expected[1])).sum() / max(n_frames, 1)

    sig = side_signal(df, side, n_frames)
    sig_i = interp_nan(sig)
    if sig_i is None or detect < 0.05:
        return dict(detect=float(detect), smooth=0.0, period=0.0, count=float(count_ok), total=0.0)

    # Temporal smoothness
    span = np.nanpercentile(sig, 95) - np.nanpercentile(sig, 5) + 1e-6
    raw_diffs = np.abs(np.diff(sig))
    valid_diffs = raw_diffs[~np.isnan(raw_diffs)]
    if len(valid_diffs) < 5:
        smooth = 0.0
    else:
        jump = np.median(valid_diffs) / span
        smooth = float(np.exp(-5.0 * jump))
    # Periodicity of whisking
    high_hz = min(band[1], 0.45 * fps)
    if high_hz <= band[0]:
        period = 0.0
    else:
        f, p = welch(sig_i - sig_i.mean(), fs=fps, nperseg=min(256, len(sig_i)))
        in_band = p[(f >= band[0]) & (f <= high_hz)].sum()
        period = float(in_band / (p.sum() + 1e-12))

    quality = (smooth + period + count_ok) / 3.0
    total = float(detect * quality)
    
    return dict(
        detect=float(detect),
        smooth=float(smooth),
        period=float(period),
        count=float(count_ok),
        total=total
    )

def score_run(csv_path, n_frames, fps):
    df = pd.read_csv(csv_path)
    L = score_side(df, "left", n_frames, fps)
    R = score_side(df, "right", n_frames, fps)
    
    return dict(
        left=L,
        right=R,
        detect=(L["detect"] + R["detect"]) / 2.0,
        smooth=(L["smooth"] + R["smooth"]) / 2.0,
        period=(L["period"] + R["period"]) / 2.0,
        count=(L["count"] + R["count"]) / 2.0,
        total=(L["total"] + R["total"]) / 2.0
    )


# Export + plotting functions

def save_run_info_txt(
    txt_path,
    video_path,
    csv_path,
    pixel_plot_path,
    trajectory_plot_path,
    fps,
    expected_frames,
    width,
    height,
    motion_threshold,
    max_gap,
    inner_margin,
    max_white_ratio,
    max_component_thickness,
    min_aspect_ratio,
    roi_left_x,
    roi_left_y,
    roi_right_x,
    roi_right_y,
    total_frames,
    dropped_left,
    dropped_right,
    dropped_any,
    scores,
    processing_time_sec,
):
    pct_left = (dropped_left / total_frames * 100) if total_frames > 0 else 0.0
    pct_right = (dropped_right / total_frames * 100) if total_frames > 0 else 0.0
    pct_any = (dropped_any / total_frames * 100) if total_frames > 0 else 0.0
    proc_fps = (total_frames/processing_time_sec) if processing_time_sec > 0 else 0.0
    mins, secs = divmod(processing_time_sec, 60)
    L = scores["left"]
    R = scores["right"]
    content = f"""====================================================
WHISKER TRACKING RUN DOCUMENTATION & PARAMETERS
====================================================
    
1. FILES
_____________________________________
- Input Video:            {video_path}
- Resolution:             {width} x {height} px at {fps:.2f} FPS with {expected_frames} expected frames
- Processing time:        {int(mins)}m {secs:.2f}s ({processing_time_sec:.2f}s total|{proc_fps:.1f} FPS)  
- Output CSV file:        {csv_path}
- White pixel ratio plot: {pixel_plot_path}
- Trajectory plot:        {trajectory_plot_path}
_____________________________________


2. PARAMETERS
_____________________________________
- ROI Left:                  x = {roi_left_x}, y = {roi_left_y}
- ROI Right:                 x = {roi_right_x}, y = {roi_right_y}
- motion_threshold:          {motion_threshold} (minimum grayscale difference between consecutive frames to detect motion)
- max_gap:                   {max_gap} px (maximum horizontal gap closed along a whisker)
- inner_margin:              {inner_margin} px (distance from the inner ROI border a whisker must reach)
- max_component_thickness:   {max_component_thickness} px (maximum allowed average vertical thickness [area/width] of a connected component to be count as real whisker)
- min_aspect_ratio:          {min_aspect_ratio} (minimum width to height ratio of a connected component to be count as real whisker)
- max_white_ratio:           {max_white_ratio} ({max_white_ratio * 100} % maximum allowed white pixel ratio in binarized and filtered mask)
_____________________________________


3. FILTERING (white pixel ratio) SUMMARY
_____________________________________
- Total number of processed frames: {total_frames}
- Dropped frames (left):            {dropped_left} ({pct_left:.2f} %)
- Dropped frames (right):           {dropped_right} ({pct_right:.2f} %)
- Dropped frames (>= one side):     {dropped_any} ({pct_any:.2f} %)
_____________________________________


4. QUALITY SCORE SUMMARY
_____________________________________
- Overall score:             {scores['total']:.4f}  (Left: {L['total']:.4f} | Right: {R['total']:.4f})
- Detection rate:            {scores['detect']:.4f}  (Left: {L['detect']:.4f} | Right: {R['detect']:.4f})
- Plausible tip count:       {scores['count']:.4f}  (Left: {L['count']:.4f} | Right: {R['count']:.4f})
- Temporal smoothness:       {scores['smooth']:.4f}  (Left: {L['smooth']:.4f} | Right: {R['smooth']:.4f})
- Periodicity of whisking:   {scores['period']:.4f}  (Left: {L['period']:.4f} | Right: {R['period']:.4f})
_____________________________________


5. PIPELINE
_____________________________________
1) Cropping ROI: 
- Extracted left and right region of interest from each video frame (regions of whisker tips)
2) Contrast enhancement + smoothing (CUDA GPU): 
- Applied local contrast enhancement and gaussian smoothing (3x3 kernel) on GPU
3) Motion detection (Frame Differencing on CUDA GPU): 
- Calculated absolute grayscale differences (absdiff) from frame to frame
- Pixels with intensity changes > motion_threshold were binarized as motion
4) Inside to outside filter + tip extraction: 
- Stitched horizontal gaps (< max_gap) along whiskers on GPU
- Excluded thick/round objects (area/width > max_component_thickness) and steep vertical artifacts (width < height * min_aspect_ratio)
- Only thin, elongated components (>= 10 px) reaching into the inner margin (inner_margin) were counted as real whiskers
- The outermost point of each real component was extracted as a whisker tip
5) Filter (white pixel ratio): 
- If the ratio of white pixels exceeded max_white_ratio, that side was discarded for the respective frame
6) Coordinate export & quality scoring: 
- Real whisker tip coordinates were converted into global frame coordinates (x_global, y_global) and saved to the CSV file
- Calculated tracking quality score (detection rate, smoothness, 5-25 Hz whisking periodicity, plausible tip count)
7) Output video (NVENC GPU Hardware Encoding): 
- Highlighted the whisker pixels in red and drew an outer tip envelope (convex hull) as a blue line on each frame before exporting the overlay video as mp4 via h264_nvenc
8) Visualization plots:
- White-pixel-ratio per frame (time-series plot) 
- Grid-density-filtered whisker tip distribution plot

====================================================
"""
    with open(txt_path, mode="w", encoding="utf-8") as f:
        f.write(content)

def filter_by_grid_density(points, bin_size=10, min_hits=15):
    if len(points) == 0:
        return points
    grid_coords = np.floor(points / bin_size).astype(int)
    _, inverse_idx, counts = np.unique(grid_coords, axis=0, return_inverse=True, return_counts=True)
    return points[counts[inverse_idx] >= min_hits]

def save_tip_distribution_plot(
    trajectory_plot_path,
    pts_left,
    pts_right,
    width,
    height,
    base_name,
    bg_frame=None,
    bg_alpha=0.50,
    bin_size=10,
    min_hits=15
):
    pts_left_arr = np.array(pts_left, dtype=np.float32) if pts_left else np.empty((0, 2), dtype=np.float32)
    pts_right_arr = np.array(pts_right, dtype=np.float32) if pts_right else np.empty((0, 2), dtype=np.float32)
    pts_left_clean = filter_by_grid_density(pts_left_arr, bin_size=bin_size, min_hits=min_hits)
    pts_right_clean = filter_by_grid_density(pts_right_arr, bin_size=bin_size, min_hits=min_hits)
    aspect_ratio = width / height
    fig, ax = plt.subplots(figsize=(10 * aspect_ratio, 10))

    if bg_frame is not None:
        bg_gray = cv2.cvtColor(bg_frame, cv2.COLOR_BGR2GRAY)
        ax.imshow(bg_gray, cmap="gray", alpha=bg_alpha, extent=[0, width, height, 0], aspect="equal", zorder=0)

    if len(pts_left_clean) > 0:
        ax.scatter(pts_left_clean[:, 0], pts_left_clean[:, 1], s=4, color="royalblue", alpha=0.35, label="Left points")
    if len(pts_right_clean) > 0:
        ax.scatter(pts_right_clean[:, 0], pts_right_clean[:, 1], s=4, color="darkorange", alpha=0.35, label="Right points")

    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Filtered whisker tip distribution – {base_name}")
    ax.set_xlabel("x coordinate (Pixel)")
    ax.set_ylabel("y coordinate (Pixel)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper center", markerscale=3)

    plt.tight_layout()
    plt.savefig(trajectory_plot_path, dpi=200)
    plt.close()


# Video processing

input_videos = []
if args.video:
    input_videos.append(args.video)
else:
    for ext in ("*.mp4",):
        input_videos.extend(glob.glob(os.path.join(input_folder, ext)))

for video_path in input_videos:
    filename = os.path.basename(video_path)
    base_name = os.path.splitext(filename)[0]
    parameter_tag = f"th{MOTION_THRESHOLD}_gap{MAX_GAP}_im{INNER_MARGIN}"
    run_folder = os.path.join(output_folder, f"{parameter_tag}_{base_name}")
    os.makedirs(run_folder, exist_ok=True)

    output_path = os.path.join(run_folder, "tips_envelope_video.mp4")
    csv_path = os.path.join(run_folder, "tips_coordinates.csv")
    
    t_start = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        continue
        
    out = FastGPUVideoWriter(output_path, fps, width, height)
    print(f"Start processing: {filename} (Encoder: {'NVENC GPU' if out.use_nvenc else 'CPU OpenCV'})")
    
    prev_gray_left = get_enhanced_gray_gpu(torch.from_numpy(first_frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]]).to(DEVICE, dtype=torch.float32))
    prev_gray_right = get_enhanced_gray_gpu(torch.from_numpy(first_frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]]).to(DEVICE, dtype=torch.float32))
    out.write(first_frame)

    total_processed_frames = 0
    dropped_left = 0
    dropped_right = 0
    dropped_any = 0

    with open(csv_path, mode="w", newline="", encoding="utf-8") as csv_file: 
        writer = csv.writer(csv_file)
        writer.writerow(["frame", "side", "tip_index", "x_global", "y_global"])
        frame_idx = 1

        ratios_left = []
        ratios_right = []
        all_tips_left = []
        all_tips_right = []

        tips_history_left = deque(maxlen=5)
        tips_history_right = deque(maxlen=5)
            
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            crop_left_gpu = torch.from_numpy(frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]]).to(DEVICE, dtype=torch.float32)
            crop_right_gpu = torch.from_numpy(frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]]).to(DEVICE, dtype=torch.float32)
          
            curr_gray_left = get_enhanced_gray_gpu(crop_left_gpu)
            curr_gray_right = get_enhanced_gray_gpu(crop_right_gpu)
          
            raw_mask_left = get_motion_mask_gpu(prev_gray_left, curr_gray_left)                             
            raw_mask_right = get_motion_mask_gpu(prev_gray_right, curr_gray_right)

            line_left, clean_mask_left, tips_left = get_outer_tip_envelope(raw_mask_left, side="left", max_gap=MAX_GAP, inner_margin=INNER_MARGIN)
            line_right, clean_mask_right, tips_right = get_outer_tip_envelope(raw_mask_right, side="right", max_gap=MAX_GAP, inner_margin=INNER_MARGIN)

            ratio_left = get_white_pixel_ratio(clean_mask_left)
            ratio_right = get_white_pixel_ratio(clean_mask_right)

            total_processed_frames += 1
            left_ok = ratio_left <= MAX_WHITE_RATIO
            right_ok = ratio_right <= MAX_WHITE_RATIO
            if not left_ok:
                dropped_left += 1
            if not right_ok:
                dropped_right += 1
            if not left_ok or not right_ok:
                dropped_any += 1

            ratios_left.append(ratio_left * 100)                          
            ratios_right.append(ratio_right * 100)                        

            if left_ok:
                for idx, (lx, ly) in enumerate(tips_left):
                    x_glob = lx + ROI_LEFT_X[0]
                    y_glob = ly + ROI_LEFT_Y[0]
                    writer.writerow([frame_idx, "left", idx, x_glob, y_glob])
                    all_tips_left.append([x_glob, y_glob])
            else:
                line_left = None
                clean_mask_left = np.zeros_like(clean_mask_left)

            if right_ok:
                for idx, (rx, ry) in enumerate(tips_right):
                    x_glob = rx + ROI_RIGHT_X[0]
                    y_glob = ry + ROI_RIGHT_Y[0]
                    writer.writerow([frame_idx, "right", idx, x_glob, y_glob])
                    all_tips_right.append([x_glob, y_glob])
            else:
                line_right = None
                clean_mask_right = np.zeros_like(clean_mask_right)

            output_frame = frame.copy()

            output_frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]][clean_mask_left > 0] = OVERLAY_COLOR
            output_frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]][clean_mask_right > 0] = OVERLAY_COLOR

            if line_left is not None:
                line_left[:, 0] += ROI_LEFT_X[0]
                line_left[:, 1] += ROI_LEFT_Y[0]
            tips_history_left.append(line_left)
            smooth_left = smooth_hull_scipy(tips_history_left, sigma_y=2.0)
            if smooth_left is not None and line_left is not None:
                cv2.polylines(output_frame, [line_left], isClosed=False, color=LINE_COLOR, thickness=2)

            if line_right is not None:
                line_right[:, 0] += ROI_RIGHT_X[0]
                line_right[:, 1] += ROI_RIGHT_Y[0]
            tips_history_right.append(line_right)
            smooth_right = smooth_hull_scipy(tips_history_right, sigma_y=2.0)
            if smooth_right is not None and line_right is not None:
                cv2.polylines(output_frame, [line_right], isClosed=False, color=LINE_COLOR, thickness=2)
              
            out.write(output_frame)
          
            prev_gray_left = curr_gray_left
            prev_gray_right = curr_gray_right
            frame_idx += 1
          
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    out.release()

    processing_time_sec = time.perf_counter() - t_start

    scores = score_run(csv_path, n_frames=total_processed_frames + 1, fps=fps)

    trajectory_plot_path = os.path.join(run_folder, "filtered_tip_distribution.png")
    save_tip_distribution_plot(
        trajectory_plot_path=trajectory_plot_path,
        pts_left=all_tips_left,
        pts_right=all_tips_right,
        width=width,
        height=height,
        base_name=base_name,
        bg_frame=first_frame,
        bg_alpha=0.50,
        bin_size=args.bin_size,
        min_hits=args.min_hits
    )

    plt.figure(figsize=(14, 5))
    plt.plot(ratios_left, label="ROI Left", color="royalblue", alpha=0.8, linewidth=1)
    plt.plot(ratios_right, label="ROI Right", color="darkorange", alpha=0.8, linewidth=1)
    plt.axhline(y=MAX_WHITE_RATIO * 100, color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({MAX_WHITE_RATIO*100:.1f} %)")
    plt.title(f"White pixel ratio – {base_name}")
    plt.xlabel("Frame")
    plt.ylabel("Amount of white pixels (%)")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    pixel_plot_path = os.path.join(run_folder, "White_pixel_ratio.png")
    plt.savefig(pixel_plot_path, dpi=150)
    plt.close()

    txt_path = os.path.join(run_folder, "run_info.txt")
    save_run_info_txt(
        txt_path=txt_path,
        video_path=video_path,
        csv_path=csv_path,
        pixel_plot_path=pixel_plot_path,
        trajectory_plot_path=trajectory_plot_path,
        fps=fps,
        expected_frames=expected_frames,
        width=width,
        height=height,
        motion_threshold=MOTION_THRESHOLD,
        max_gap=MAX_GAP,
        inner_margin=INNER_MARGIN,
        max_white_ratio=MAX_WHITE_RATIO,
        max_component_thickness=MAX_COMPONENT_THICKNESS,
        min_aspect_ratio=MIN_ASPECT_RATIO,
        roi_left_x=ROI_LEFT_X,
        roi_left_y=ROI_LEFT_Y,
        roi_right_x=ROI_RIGHT_X,
        roi_right_y=ROI_RIGHT_Y,
        total_frames=total_processed_frames,
        dropped_left=dropped_left,
        dropped_right=dropped_right,
        dropped_any=dropped_any,
        scores=scores,
        processing_time_sec=processing_time_sec
    )

    print(f"Video saved: {output_path}")
    print(f"CSV saved: {csv_path}")
    print(f"Tip distribution plot saved: {trajectory_plot_path}")
    print(f"Pixel ratio plot saved: {pixel_plot_path}")
    print(f"Run info saved: {txt_path}")

print("Done")