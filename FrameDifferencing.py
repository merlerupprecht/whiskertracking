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


clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
MOTION_THRESHOLD = 10
OVERLAY_COLOR = (0, 0, 255)

def get_enhanced_gray(crop_bgr): # CLAHE filter
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    enhanced = clahe.apply(gray)
    return cv2.GaussianBlur(enhanced, (3, 3), 0)

def get_motion_mask(prev_gray, curr_gray): # motion maks
    diff = cv2.absdiff(curr_gray, prev_gray)
    _, mask = cv2.threshold(diff, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
    return mask

# Video processing
input_videos = []
for ext in ("*.mp4"):
    input_videos.extend(glob.glob(os.path.join(input_folder, ext)))

print(f"Videos found: {len(input_videos)}\n")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

for video_path in input_videos:
    filename = os.path.basename(video_path)
    base_name = os.path.splitext(filename)[0]
    output_path = os.path.join(output_folder, f"overlay_{filename}")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        continue
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # ROIs 1st frame = reference
    prev_gray_left = get_enhanced_gray(first_frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]])
    prev_gray_right = get_enhanced_gray(first_frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]])
    masks_left_list = []         # optional to save frames in numpy array
    masks_right_list = []
    out.write(first_frame)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Crop both ROIs + CLAHE filter
        crop_left = frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]]
        crop_right = frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]]
        curr_gray_left = get_enhanced_gray(crop_left)
        curr_gray_right = get_enhanced_gray(crop_right)
        # motion mask
        mask_left = get_motion_mask(prev_gray_left, curr_gray_left)
        mask_right = get_motion_mask(prev_gray_right, curr_gray_right)
        # optional to save frames in numpy array
        masks_left_list.append((mask_left > 0).astype(np.uint8))
        masks_right_list.append((mask_right > 0).astype(np.uint8))
        # Copy original frame + overlay ROI movement
        output_frame = frame.copy()
        output_frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]][mask_left > 0] = OVERLAY_COLOR
        output_frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]][mask_right > 0] = OVERLAY_COLOR
        out.write(output_frame)
        # new reference frames
        prev_gray_left = curr_gray_left
        prev_gray_right = curr_gray_right
        
    cap.release()
    out.release()
    print(f"Saved: {output_path}\n")                                        # control step

    np.save(os.path.join(output_folder, f"{base_name}_binary_left.npy"), np.array(masks_left_list, dtype=np.uint8))           # optional to save frames in numpy array
    np.save(os.path.join(output_folder, f"{base_name}_binary_right.npy"), np.array(masks_right_list, dtype=np.uint8))

print("Done")