import os
import glob
import cv2
import argparse
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("-th", "--motion_threshold", type=int, default=8)
parser.add_argument("-gap", "--max_gap", type=int, default=25)
parser.add_argument("-im", "--inner_margin", type=int, default=25)
parser.add_argument("--max_white_ratio", type=float, default=0.04)
parser.add_argument("--input_folder", type=str, default="Data/Input_Video")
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


clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

def get_enhanced_gray(crop_bgr):
   gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
   enhanced = clahe.apply(gray)
   return cv2.GaussianBlur(enhanced, (3, 3), 0)

def get_motion_mask(prev_gray, curr_gray):
   diff = cv2.absdiff(curr_gray, prev_gray)
   _, mask = cv2.threshold(diff, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
   return mask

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

def get_white_pixel_ratio(mask):
   return np.count_nonzero(mask) / mask.size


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
   plot_path = os.path.join(output_folder, f"clean_white_ratio_{parameter_tag}_{base_name}.png")

   cap = cv2.VideoCapture(video_path)
   ret, first_frame = cap.read()
   if not ret:
       cap.release()
       continue

   prev_gray_left = get_enhanced_gray(first_frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]])
   prev_gray_right = get_enhanced_gray(first_frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]])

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

       _, clean_mask_left, _ = get_outer_tip_envelope(raw_mask_left, side="left", max_gap=MAX_GAP, inner_margin=INNER_MARGIN)
       _, clean_mask_right, _ = get_outer_tip_envelope(raw_mask_right, side="right", max_gap=MAX_GAP, inner_margin=INNER_MARGIN)

       ratios_left.append(get_white_pixel_ratio(clean_mask_left) * 100)
       ratios_right.append(get_white_pixel_ratio(clean_mask_right) * 100)

       prev_gray_left = curr_gray_left
       prev_gray_right = curr_gray_right

   cap.release()

   frames = range(1, len(ratios_left) + 1)
   plt.figure(figsize=(14, 5))
   plt.plot(frames, ratios_left, label="Left ROI", color="royalblue", alpha=0.85, linewidth=1)
   plt.plot(frames, ratios_right, label="Right ROI", color="darkorange", alpha=0.85, linewidth=1)
   plt.axhline(y=MAX_WHITE_RATIO * 100, color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({MAX_WHITE_RATIO * 100:.1f} %)")
   plt.title(f"White pixel ratio – {base_name}")
   plt.xlabel("Frame")
   plt.ylabel("White pixel amount (%)")
   plt.legend(loc="upper right")
   plt.grid(True, alpha=0.3)
   plt.tight_layout()
   plt.savefig(plot_path, dpi=150)
   plt.close()
   print(f"Plot saved: {plot_path}\n")

print("Done")