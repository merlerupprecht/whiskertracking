import cv2 # edits single frames
import numpy as np # save raw data as numpy array

# Upload videos
input_video = "c:/Code/Test/OPI2661_20251007_1600_S8_P2_topcam_cut.mp4"
#input_video = "C:/Users/andreas/Documents/Neuroscience 2026/Labrotation/Urlaubsvideo_cut.mp4"
# q:/JosephineTimm/fuerMerle/OPI2757_20261026_1535_S2_B2_frontcam.mp4
# q:/JosephineTimm/fuerMerle/OPI2757_20261026_1535_S2_B2_topcam.mp4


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

#print(video_array)

np.save("video_raw_data", video_array)



# visualize frames with Matplotlib

import matplotlib.pyplot as plt

# check shape + how many frames the array contains

print(video_array.shape) # output: [number_frames, height, width, channels]

# select and visualize first frame

first_frame = video_array[0] # [0] first frame, [-1] last frame => zero-based indexing

plt.figure(figsize=(8,6))
plt.imshow(first_frame, cmap='gray')
plt.title("First Frame")
plt.axis('off')
plt.show()

# visualize many frames next to each other

frame_indices = [0,1,2,3]

fig, axes = plt.subplots(1,4,figsize=(16,4)) # saves total image in fig and list of 4 single plots in axes

# for loop connects 4 plot areas (axes) with 4 frame numbers (frame_indices)
# ax is one plot area and idx is one index

for ax, idx in zip(axes, frame_indices):    # first element of axes is assigned to ax, first element of frame_indices to idx
    picture = video_array[idx]              # extracts only one frame
    if picture.ndim == 3:                   # checks whether frame has 3 dimensions
        ax.imshow(picture, cmap='gray')     # plots frame on area ax in gray
    else:
        ax.imshow(picture, cmap='gray')
    ax.set_title(f"Frame {idx}")            # sets title for each single frame, f-string to have variables in text
    ax.axis('off')                          # without axis numbers
plt.tight_layout                            # plots all 4 pictures in one layout
plt.show()
