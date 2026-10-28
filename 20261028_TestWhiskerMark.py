# define a region of interest
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.filters import frangi

video_array = np.load("video_raw_data.npy")

image = video_array[10].copy()

height, width = image.shape[:2]

image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

region_of_interest_image = image_gray[0:400,0:1440]

cv2.imshow('Region of Interest', region_of_interest_image)
cv2.waitKey(0)
cv2.destroyAllWindows()


# cv2.createCLAHE to improve local contrast
clahe = cv2.createCLAHE(clipLimit=3, tileGridSize=(8,8))
clahe_image = clahe.apply(region_of_interest_image)

cv2.imshow('Original', region_of_interest_image)
cv2.imshow('Improved contrast', clahe_image)
cv2.waitKey(0)
cv2.destroyAllWindows()


# cv2.GaussianBlur to reduce noise
blurred = cv2.GaussianBlur(clahe_image, (3,3), 0)

cv2.imshow('Original', clahe_image)
cv2.imshow('Gaussian Blurred', blurred)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Frangi filter to detect continuous ridges
frangi_image = frangi(blurred, sigmas=range(1,3), scale_step=0.5, black_ridges=True)
norm_frangi = cv2.normalize(frangi_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

cv2.imshow('Original', blurred)
cv2.imshow('Filtered Whisker', norm_frangi)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Otsu thresholding separates background from lines
_, whisker_binary = cv2.threshold(norm_frangi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

cv2.imshow('Original', norm_frangi)
cv2.imshow('Otsu thresholding', whisker_binary)
cv2.waitKey(0)
cv2.destroyAllWindows()


# cv2.adaptiveThreshold
#adaptive_gaussian = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 7)
#cv2.imshow('Original', blurred)
#cv2.imshow('Adaptive Thresholding', adaptive_gaussian)
#cv2.waitKey(0)
#cv2.destroyAllWindows()