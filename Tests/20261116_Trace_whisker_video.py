import cv2
import numpy as np

NPY_LEFT_PATH = "Data/OPI2756_20261027_1357_S3_H1_frontcam_840_843_cut_binary_left.npy"
NPY_RIGHT_PATH = "Data/OPI2756_20261027_1357_S3_H1_frontcam_840_843_cut_binary_right.npy"
OUTPUT_VIDEO_PATH = "Data/whisker_tracing_output.mp4"
FPS = 200.0  
MAX_GAP = 25  


def trace_whiskers_from_inside(binary_mask, side="left", max_gap=5):
   h, w = binary_mask.shape
   mask = (binary_mask > 0).astype(np.uint8)

   # Stitch pixels of same whisker together
   bridge_kernel = np.ones((3, max_gap * 2 + 1), np.uint8)
   bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, bridge_kernel)
   num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)

   # start zone
   inner_margin = 25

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
   vis = np.zeros((raw_mask.shape[0], raw_mask.shape[1], 3), dtype=np.uint8)
   # ignored noise in red
   vis[(raw_mask > 0) & (clean_mask == 0)] = (0, 0, 255)
   # signal in green
   vis[clean_mask > 0] = (0, 255, 0)
   # tips in blue
   for pt in tips:
       cv2.circle(vis, pt, 4, (255, 0, 0), -1)
   if len(tips) >= 2:
       cv2.polylines(vis, [np.array(tips, dtype=np.int32)], False, (255, 0, 0), 1)

   return vis


masks_left = np.load(NPY_LEFT_PATH)
masks_right = np.load(NPY_RIGHT_PATH)

num_frames = min(len(masks_left), len(masks_right))
h, w_left = masks_left[0].shape
_, w_right = masks_right[0].shape
combined_width = w_left + w_right

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, FPS, (combined_width, h))

for frame_idx in range(num_frames):
   frame_left = masks_left[frame_idx]
   frame_right = masks_right[frame_idx]

   tips_left, clean_left = trace_whiskers_from_inside(frame_left, side="left", max_gap=MAX_GAP)
   tips_right, clean_right = trace_whiskers_from_inside(frame_right, side="right", max_gap=MAX_GAP)

   vis_l = visualize_side(frame_left, clean_left, tips_left)
   vis_r = visualize_side(frame_right, clean_right, tips_right)

   combined = np.hstack((vis_l, vis_r))
   
   cv2.putText(combined, f"Frame: {frame_idx}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

   out.write(combined)

out.release()
print(f"Video mit {num_frames} Frames gespeichert unter: {OUTPUT_VIDEO_PATH}")