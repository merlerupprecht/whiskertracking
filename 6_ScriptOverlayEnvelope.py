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
parser.add_argument("-wr", "--max_white_ratio", type=int, default=0.04)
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

   with open(csv_path, mode="w", newline="", encoding="utf-8") as csv_file: 
     writer = csv.writer(csv_file)
     writer.writerow(["frame", "side", "tip_index", "x_global", "y_global", "pixel_ratio"])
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

         ratios_left.append(ratio_left * 100)                           # only for plot
         ratios_right.append(ratio_right * 100)                         # only for plot

         if ratio_left <= MAX_WHITE_RATIO:
             for idx, (lx, ly) in enumerate(tips_left):
                 writer.writerow([frame_idx, "left", idx, lx + ROI_LEFT_X[0], ly + ROI_LEFT_Y[0], ratio_left])
         else:
             line_left = None
             clean_mask_left = np.zeros_like(raw_mask_left)
         if ratio_right <= MAX_WHITE_RATIO:
             for idx, (rx, ry) in enumerate(tips_right):
                 writer.writerow([frame_idx, "right", idx, rx + ROI_RIGHT_X[0], ry + ROI_RIGHT_Y[0], ratio_right])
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
       
   cap.release()
   out.release()
   print(f"Video saved: {output_path}")
   print(f"CSV saved: {csv_path}\n")
   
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