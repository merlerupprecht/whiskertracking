import os
import glob
import cv2
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Arguments
parser = argparse.ArgumentParser()
parser.add_argument("-th", "--motion_threshold", type=int, default=8)
parser.add_argument("-gap", "--max_gap", type=int, default=25)
parser.add_argument("-im", "--inner_margin", type=int, default=25)
parser.add_argument("-wr", "--max_white_ratio", type=float, default=0.04)
parser.add_argument("--input_folder", type=str, default="Data/Input_Cut")
parser.add_argument("--output_folder", type=str, default="Data")
parser.add_argument("--video", type=str, default=None)
parser.add_argument("--num_threads", type=int, default=0)

args = parser.parse_args()
MOTION_THRESHOLD = args.motion_threshold
MAX_GAP = args.max_gap
INNER_MARGIN = args.inner_margin
MAX_WHITE_RATIO = args.max_white_ratio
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

# Parameters + Functions
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
OVERLAY_COLOR = (0, 0, 255)   
LINE_COLOR = (255, 0, 0)   

def get_enhanced_gray(crop_bgr):
   gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
   enhanced = clahe.apply(gray)
   return cv2.GaussianBlur(enhanced, (3, 3), 0)

def get_motion_mask(prev_gray, curr_gray):
   diff = cv2.absdiff(curr_gray, prev_gray)
   _, mask = cv2.threshold(diff, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
   return mask

def get_white_pixel_ratio(mask):
    return np.count_nonzero(mask)/mask.size

def get_outer_tip_envelope(mask, side="left", max_gap=5, inner_margin=35):
   h, w = mask.shape
   bridge_kernel = np.ones((3, max_gap * 2 + 1), np.uint8)
   bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, bridge_kernel)
   
   num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
   tips = []
   clean_mask = np.zeros_like(mask)
   
   for label_id in range(1, num_labels):
       if stats[label_id, cv2.CC_STAT_AREA] < 10:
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

def save_run_info_txt(
        txt_path,
        video_path,
        csv_path,
        fps,
        expected_frames,
        width,
        height,
        motion_threshold,
        max_gap,
        inner_margin,
        max_white_ratio,
        roi_left_x,
        roi_left_y,
        roi_right_x,
        roi_right_y,
        total_frames,
        dropped_left,
        dropped_right,
        dropped_any,
):
    pct_left = (dropped_left / total_frames * 100) if total_frames > 0 else 0.0
    pct_right = (dropped_right / total_frames * 100) if total_frames > 0 else 0.0
    pct_any = (dropped_any / total_frames * 100) if total_frames > 0 else 0.0
    content = f"""====================================================
WHISKER TRACKING RUN DOCUMENTATION & PARAMETERS
====================================================
    
1. FILES
_____________________________________
- Input Video: {video_path}
- Resolution: {width} x {height} px at {fps:.2f} FPS with {expected_frames} expected frames
- Output CSV file: {csv_path}
_____________________________________

2. PARAMETERS
_____________________________________
- ROI Left:           x = {roi_left_x}, y = {roi_left_y}
- ROI Right:          x = {roi_right_x}, y = {roi_right_y}
- motion_threshold:   {motion_threshold} (minimum grayscale difference between consecutive frames to detect motion)
- max_gap:            {max_gap} px (maximum horizontal gap closed along a whisker)
- inner_margin:       {inner_margin} px (distance from the inner ROI border a whisker must reach)
- max_white_ratio:    {max_white_ratio} ({max_white_ratio * 100} % maximum allowed white pixel ratio in binarized and filtered mask)
_____________________________________

3. FILTERING (white pixel ratio) SUMMARY
_____________________________________
- Total number of processed frames: {total_frames}
- Dropped frames (left): {dropped_left} ({pct_left:.2f} %)
- Dropped frames (right): {dropped_right} ({pct_right:.2f} %)
- Dropped frames (>= one side): {dropped_any} ({pct_any:.2f} %)
_____________________________________

4. PIPELINE
_____________________________________
1) Cropping ROI: 
    - Extracted left and right region of interest from each video frame (regions of whisker tips)
2) Contrast enhancement + smoothing: 
    - Applied CLAHE contrast enhancement (clipLimit=3.0, tileGridSize=8x8) and gaussian smoothing (3x3 kernel)
3) Motion detection (Frame Differencing): 
    - Calculated absolute grayscale differences (absdiff) from frame to frame
    - Pixels with intensity changes > motion_threshold were binarized as motion
4) Inside to outside filter + tip extraction: 
    - Stitched horizontal gaps (< max_gap) along whiskers
    - Only connected components (>= 10 px) reaching into the inner margin (inner_margin) were counted as real whiskers
    - The outermost point of each real component was extracted as a whisker tip
5) Filter (white pixel ratio): 
    - If the ratio of white pixels exceeded max_white_ratio, that side was discarded for the respective frame
6) Coordinate export: 
    - Real whisker tip coordinates were converted into global frame coordinates (x_global, y_global) and saved to the CSV file
7) Output video: 
    - Highlighted the whisker pixels in red and drew an outer tip envelope (convex hull) as a blue line on each frame before exporting the overlay video as mp4

====================================================
"""
    with open(txt_path, mode="w", encoding="utf-8") as f:
        f.write(content)
        

# Video processing
input_videos = []
if args.video:
    input_videos.append(args.video)
else:
    for ext in ("*.mp4",):
        input_videos.extend(glob.glob(os.path.join(input_folder, ext)))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

for video_path in input_videos:
   filename = os.path.basename(video_path)
   base_name = os.path.splitext(filename)[0]
   parameter_tag = f"th{MOTION_THRESHOLD}_gap{MAX_GAP}_im{INNER_MARGIN}"
   output_path = os.path.join(output_folder, f"tips_envelope_{parameter_tag}_{filename}")
   csv_path = os.path.join(output_folder, f"tips_coordinates_{parameter_tag}_{base_name}.csv")
   
   cap = cv2.VideoCapture(video_path)
   fps = cap.get(cv2.CAP_PROP_FPS)
   width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
   height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
   
   ret, first_frame = cap.read()
   if not ret:
       cap.release()
       continue
       
   out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))   
   prev_gray_left = get_enhanced_gray(first_frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]])
   prev_gray_right = get_enhanced_gray(first_frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]])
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
        
     while cap.isOpened():
         ret, frame = cap.read()
         if not ret:
             break
         crop_left = frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]]
         crop_right = frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]]
       
         curr_gray_left = get_enhanced_gray(crop_left)
         curr_gray_right = get_enhanced_gray(crop_right)
       
         raw_mask_left = get_motion_mask(prev_gray_left, curr_gray_left)                             
         raw_mask_right = get_motion_mask(prev_gray_right, curr_gray_right)

         line_left, clean_mask_left, tips_left = get_outer_tip_envelope(raw_mask_left, side="left", max_gap=MAX_GAP, inner_margin=INNER_MARGIN)
         line_right, clean_mask_right, tips_right = get_outer_tip_envelope(raw_mask_right, side="right", max_gap=MAX_GAP, inner_margin=INNER_MARGIN)

         ratio_left = get_white_pixel_ratio(clean_mask_left)
         ratio_right = get_white_pixel_ratio(clean_mask_right)

         total_processed_frames = total_processed_frames + 1                    # count dropped frames
         left_ok = ratio_left <= MAX_WHITE_RATIO
         right_ok = ratio_right <= MAX_WHITE_RATIO
         if not left_ok:
             dropped_left = dropped_left + 1
         if not right_ok:
             dropped_right = dropped_right + 1
         if not left_ok or not right_ok:
             dropped_any = dropped_any + 1

         ratios_left.append(ratio_left * 100)                           # only for plot
         ratios_right.append(ratio_right * 100)                         # only for plot

         if left_ok:
             for idx, (lx, ly) in enumerate(tips_left):
                 writer.writerow([frame_idx, "left", idx, lx + ROI_LEFT_X[0], ly + ROI_LEFT_Y[0]])
         else:
             line_left = None
             clean_mask_left = np.zeros_like(raw_mask_left)
         if right_ok:
             for idx, (rx, ry) in enumerate(tips_right):
                 writer.writerow([frame_idx, "right", idx, rx + ROI_RIGHT_X[0], ry + ROI_RIGHT_Y[0]])
         else:
             line_right = None
             clean_mask_right = np.zeros_like(raw_mask_right)
       
         output_frame = frame.copy()
         # only whisker red
         output_frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]][clean_mask_left > 0] = OVERLAY_COLOR
         output_frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]][clean_mask_right > 0] = OVERLAY_COLOR
       
         if line_left is not None:
             line_left[:, 0] += ROI_LEFT_X[0]
             line_left[:, 1] += ROI_LEFT_Y[0]
             cv2.polylines(output_frame, [line_left], isClosed=False, color=LINE_COLOR, thickness=2)           
         if line_right is not None:
             line_right[:, 0] += ROI_RIGHT_X[0]
             line_right[:, 1] += ROI_RIGHT_Y[0]
             cv2.polylines(output_frame, [line_right], isClosed=False, color=LINE_COLOR, thickness=2)
           
         out.write(output_frame)
       
         prev_gray_left = curr_gray_left
         prev_gray_right = curr_gray_right
         frame_idx = frame_idx + 1
       
   expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
   cap.release()
   out.release()

   txt_path = os.path.join(output_folder, f"run_info_{parameter_tag}_{base_name}.txt")
   save_run_info_txt(
       txt_path = txt_path,
       video_path = video_path,
       csv_path = csv_path,
       fps = fps,
       expected_frames= expected_frames,
       width = width,
       height = height,
       motion_threshold= MOTION_THRESHOLD,
       max_gap= MAX_GAP,
       inner_margin=INNER_MARGIN,
       max_white_ratio= MAX_WHITE_RATIO,
       roi_left_x=ROI_LEFT_X,
       roi_left_y=ROI_LEFT_Y,
       roi_right_x=ROI_RIGHT_X,
       roi_right_y=ROI_RIGHT_Y,
       total_frames=total_processed_frames,
       dropped_left=dropped_left,
       dropped_right=dropped_right,
       dropped_any= dropped_any
   )

   print(f"Video saved: {output_path}")
   print(f"CSV saved: {csv_path}")
   print(f"Run info saved: {txt_path}\n")
   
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
   plot_path = os.path.join(output_folder, f"white_ratio_{parameter_tag}_{base_name}.png")
   plt.savefig(plot_path, dpi=150)
   plt.close()
   print(f"Plot saved: {plot_path}")

print("Done")