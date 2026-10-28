# Pseudocode for canny edge detection in openCV

import cv2
import numpy as np

# Load array and select specific frame
video_array = np.load("video_raw_data.npy")
frame_10 = video_array[10].copy() 

# Convert to grayscale
gray = cv2.cvtColor(frame_10, cv2.COLOR_BGR2GRAY)

# Detect edges using Canny method
edges = cv2.Canny(gray, 150, 300)

# Display the image with edges
frame_10[edges == 255] = (255, 0, 0)
cv2.imshow('Canny Edges', frame_10)
cv2.waitKey(0)
cv2.destroyAllWindows()