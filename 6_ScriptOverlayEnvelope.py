import os
import glob
import cv2
import numpy as np

input_folder = "Data/Input_Cut"
output_folder = "Data"
os.makedirs(output_folder, exist_ok=True)

# ROI
ROI_LEFT_Y = (240, 820)
ROI_LEFT_X = (0, 360)
ROI_RIGHT_Y = (240, 820)
ROI_RIGHT_X = (1080, 1440)

# Parameters + Functions
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
MOTION_THRESHOLD = 8
OVERLAY_COLOR = (0, 0, 255)   
LINE_COLOR = (255, 0, 0)   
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
       return None, clean_mask
       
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
       
   return np.array(hull, dtype=np.int32), clean_mask


# Video processing
input_videos = []
for ext in ("*.mp4",):
   input_videos.extend(glob.glob(os.path.join(input_folder, ext)))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

for video_path in input_videos:
   filename = os.path.basename(video_path)
   output_path = os.path.join(output_folder, f"tips_envelope_{filename}")
   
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
       
       # Filtered whisker mask + convex hull
       line_left, clean_mask_left = get_outer_tip_envelope(raw_mask_left, side="left", max_gap=MAX_GAP, inner_margin=INNER_MARGIN)
       line_right, clean_mask_right = get_outer_tip_envelope(raw_mask_right, side="right", max_gap=MAX_GAP, inner_margin=INNER_MARGIN)
       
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
       
   cap.release()
   out.release()
   print(f"Saved: {output_path}\n")

print("Done")