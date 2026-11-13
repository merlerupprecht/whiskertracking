import cv2
import os
import glob

input_folder = "Data/Input_Videos"
output_folder = "Data/Output_Videos"
os.makedirs(output_folder, exist_ok=True)


# ROI left + right
ROI_LEFT_Y = (233, 820)
ROI_LEFT_X = (0, 450)
ROI_RIGHT_Y = (233, 820)
ROI_RIGHT_X = (950, 1440)


# contrast enhancement
clahe = cv2.createCLAHE(clipLimit=7, tileGridSize=(8,8))
def apply_clahe(crop_img):
    gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


# Both ROIs must have the same measures
w_left = ROI_LEFT_X[1] - ROI_LEFT_X[0]
h_left = ROI_LEFT_Y[1] - ROI_LEFT_Y[0]
w_right = ROI_RIGHT_X[1] - ROI_RIGHT_X[0]
h_right = ROI_RIGHT_Y[1] - ROI_RIGHT_Y[0]
assert (w_left, h_left) == (w_right, h_right)


# Video processing
input_videos = []
for ext in ("*.mp4"):
   input_videos.extend(glob.glob(os.path.join(input_folder, ext)))

print(f"Videos found: {len(input_videos)}") # control step

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

for video_path in input_videos:
   base_name = os.path.splitext(os.path.basename(video_path))[0]
   output_path_left = os.path.join(output_folder, f"{base_name}_left.mp4")
   output_path_right = os.path.join(output_folder, f"{base_name}_right_flipped.mp4")
   
   cap = cv2.VideoCapture(video_path)
   fps = cap.get(cv2.CAP_PROP_FPS)
   output_left = cv2.VideoWriter(output_path_left, fourcc, fps, (w_left, h_left))
   output_right = cv2.VideoWriter(output_path_right, fourcc, fps, (w_right, h_right))

   print(f"Processing: {base_name} ...") # control step
   
   while cap.isOpened():
       ret, frame = cap.read()
       if not ret:
           break
       
       crop_left = frame[ROI_LEFT_Y[0]:ROI_LEFT_Y[1], ROI_LEFT_X[0]:ROI_LEFT_X[1]]          # crop videos (1st step)
       crop_right = frame[ROI_RIGHT_Y[0]:ROI_RIGHT_Y[1], ROI_RIGHT_X[0]:ROI_RIGHT_X[1]]

       crop_right_flip = cv2.flip(crop_right, 1)                                            # flip right video (2nd step)

       crop_left_clahe = apply_clahe(crop_left)                                             # enhance contrast (3rd step)
       crop_right_clahe = apply_clahe(crop_right_flip)

       output_left.write(crop_left_clahe)
       output_right.write(crop_right_clahe)
       
   cap.release()
   output_left.release()
   output_right.release()
   print(f"  -> Done: {base_name}_left.mp4") # control step
   print(f"  -> Done: {base_name}_right_flipped.mp4\n")

print("Video processing done")
