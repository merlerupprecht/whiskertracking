import os
import glob
import csv
import cv2
import numpy as np


input_folder = "Data/Input_Cut"
output_folder = "Data"
os.makedirs(output_folder, exist_ok=True)

ROI_LEFT_Y = (240, 820)
ROI_LEFT_X = (0, 360)
ROI_RIGHT_Y = (240, 820)
ROI_RIGHT_X = (1080, 1440)


clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
MOTION_THRESHOLD = 8
MAX_GAP = 25          
INNER_MARGIN = 25     

def get_enhanced_gray(crop_bgr):
   gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
   enhanced = clahe.apply(gray)
   return cv2.GaussianBlur(enhanced, (3, 3), 0)

def get_motion_mask(prev_gray, curr_gray):
   diff = cv2.absdiff(curr_gray, prev_gray)
   _, mask = cv2.threshold(diff, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
   return mask

def trace_whiskers_from_inside(binary_mask, side="left", max_gap=25, inner_margin=25):
   h, w = binary_mask.shape
   mask = (binary_mask > 0).astype(np.uint8)

   bridge_kernel = np.ones((3, max_gap * 2 + 1), np.uint8)
   bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, bridge_kernel)
   num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)

   tips = []
   valid_whiskers_mask = np.zeros_like(mask)
   for label_id in range(1, num_labels):
       if stats[label_id, cv2.CC_STAT_AREA] < 10:
           continue
       ys, xs = np.where(labels == label_id)

       if side == "left":
           if np.max(xs) >= (w - inner_margin):
               component_mask = (labels == label_id) & (mask > 0)
               valid_whiskers_mask[component_mask] = 255
               real_ys, real_xs = np.where(component_mask)
               if len(real_xs) > 0:
                   tip_idx = np.argmin(real_xs)
                   tips.append((int(real_xs[tip_idx]), int(real_ys[tip_idx])))
       elif side == "right":
           if np.min(xs) <= inner_margin:
               component_mask = (labels == label_id) & (mask > 0)
               valid_whiskers_mask[component_mask] = 255
               real_ys, real_xs = np.where(component_mask)
               if len(real_xs) > 0:
                   tip_idx = np.argmax(real_xs)
                   tips.append((int(real_xs[tip_idx]), int(real_ys[tip_idx])))

   tips.sort(key=lambda p: p[1])
   return tips, valid_whiskers_mask

def visualize_side(raw_mask, clean_mask, tips):
   """Erzeugt die schwarze ROI-Ansicht mit Rot (Rauschen), Grün (Whisker) und Blau (Spitzen)."""
   vis = np.zeros((raw_mask.shape[0], raw_mask.shape[1], 3), dtype=np.uint8)
   # noise in red
   vis[(raw_mask > 0) & (clean_mask == 0)] = (0, 0, 255)
   # whisker in green
   vis[clean_mask > 0] = (0, 255, 0)
   # tips in blue
   for pt in tips:
       cv2.circle(vis, pt, 4, (255, 0, 0), -1)
   if len(tips) >= 2:
       cv2.polylines(vis, [np.array(tips, dtype=np.int32)], False, (255, 0, 0), 1)
   return vis


input_videos = []
for ext in ("*.mp4",):
   input_videos.extend(glob.glob(os.path.join(input_folder, ext)))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

for video_path in input_videos:
   filename = os.path.basename(video_path)
   base_name = os.path.splitext(filename)[0]
   output_path = os.path.join(output_folder, f"roi_tracing_{filename}")
   csv_path = os.path.join(output_folder, f"tips_coordinates_{base_name}.csv")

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

   out.write(np.zeros((height, width, 3), dtype=np.uint8))

   with open(csv_path, mode="w", newline="", encoding="utf-8") as csv_file:
       writer = csv.writer(csv_file)
       writer.writerow(["frame", "side", "tip_index", "x_global", "y_global"])
       frame_idx = 1
       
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
           
           tips_left, clean_left = trace_whiskers_from_inside(raw_mask_left, side="left", max_gap=MAX_GAP, inner_margin=INNER_MARGIN)
           tips_right, clean_right = trace_whiskers_from_inside(raw_mask_right, side="right", max_gap=MAX_GAP, inner_margin=INNER_MARGIN)

           for idx, (lx, ly) in enumerate(tips_left):
               writer.writerow([frame_idx, "left", idx, lx + ROI_LEFT_X[0], ly + ROI_LEFT_Y[0]])
           for idx, (rx, ry) in enumerate(tips_right):
               writer.writerow([frame_idx, "right", idx, rx + ROI_RIGHT_X[0], ry + ROI_RIGHT_Y[0]])
           
           vis_left = visualize_side(raw_mask_left, clean_left, tips_left)
           vis_right = visualize_side(raw_mask_right, clean_right, tips_right)
           
           black_canvas = np.zeros((height, width, 3), dtype=np.uint8)
           black_canvas[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]] = vis_left
           black_canvas[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]] = vis_right
           
           out.write(black_canvas)
           prev_gray_left = curr_gray_left
           prev_gray_right = curr_gray_right
           frame_idx = frame_idx + 1
   cap.release()
   out.release()
   print(f"Video saved: {output_path}")
   print(f"CSV saved: {csv_path}\n")

print("Done")