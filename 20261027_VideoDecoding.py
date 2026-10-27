import cv2 # edits single frames
import numpy as np # save raw data as numpy array

# Upload videos
input_video = "c:/Code/Test/OPI2661_20251007_1600_S8_P2_topcam_cut.mp4"


# Convert video in numpy array, frame by frame (decoded) 
# cv2.VideoCapture(import_video) opens the video file
# cap.isOpened() check whether video opened successfully
# cap.read() reads + decodes the next frame from the video

def video_to_np(video):
    cap = cv2.VideoCapture(video)
    frames_list = [] # empty before loop
    while cap.isOpened():
        ret, frame = cap.read() # return value == TRUE => cap.read() can read next frame + frames contains pixel data from the next frame
        if not ret: # when cap.read() cannot read a next frame anymore 
            break 
        frames_list.append(frame) # adds frame information to list
    cap.release() # why?
    return np.array(frames_list)

video = input_video

video_array = video_to_np(video)

print(video_array)

np.save("video_raw_data", video_array)

