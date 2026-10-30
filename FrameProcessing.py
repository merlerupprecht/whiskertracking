# Required packages
import cv2
import numpy as np
from skimage.filters import meijering

# Select video frame
video_array = np.load("video_raw_data_OPI2757_front.npy")
image = video_array[1000].copy()
height, width = image.shape[:2]
image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Define ROI
ROI_image_right = image_gray[250:800,1040:1440] 
ROI_image_left = image_gray[250:800,0:400]

ROI_heigth = ROI_image_right.shape[0]
margin_width = 25
margin = np.zeros((ROI_heigth, margin_width), dtype = ROI_image_left.dtype)

combined_ROI = np.hstack((ROI_image_left, margin, ROI_image_right))

# Improve local contrast
clahe = cv2.createCLAHE(clipLimit=10, tileGridSize=(8,8))
clahe_image = clahe.apply(combined_ROI)

# Gaussian Filter
blurred = cv2.GaussianBlur(clahe_image, (7,7), 0)

# Top Hat Transform
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7,7))
tophat_image = cv2.morphologyEx(blurred, cv2.MORPH_TOPHAT, kernel)
blackhat_image = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel)
combined_tophat = np.maximum(blackhat_image, tophat_image)

# Meijering Filter
meijering_light = meijering(combined_tophat, sigmas=np.arange(1.0 ,2.0 , 0.5), alpha=None, black_ridges=False, mode='reflect', cval=0)
norm_meijering = cv2.normalize(meijering_light, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

# Otsu thresholding
threshold_value = 0
_, whisker_binary = cv2.threshold(norm_meijering, threshold_value, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

cv2.imshow('Original', combined_ROI)
cv2.imshow('Otsu thresholding', whisker_binary)
cv2.waitKey(0)
cv2.destroyAllWindows()