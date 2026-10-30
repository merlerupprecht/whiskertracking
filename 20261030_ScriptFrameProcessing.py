# Required packages
import cv2
import numpy as np
from skimage.filters import meijering

def frame_whisker(frame, sigmas=np.arange(1.0 ,2.0 , 0.5)):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
    left, right = gray[250:800,0:400], gray[250:800,1040:1440]
    margin = np.zeros((left.shape[0], 25), dtype = left.dtype)
    combined_ROI = np.hstack((left, margin, right))

    clahe = cv2.createCLAHE(clipLimit=10, tileGridSize=(8,8))
    blurred = cv2.GaussianBlur(clahe.apply(combined_ROI), (7,7), 0)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7,7))
    tophat = np.maximum(
        cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel),
        cv2.morphologyEx(blurred, cv2.MORPH_TOPHAT, kernel)
    )

    meijering_light = meijering(tophat, sigmas=sigmas, black_ridges=False, mode='reflect', cval=0)
    norm_mei = cv2.normalize(meijering_light, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    _, whisker_binary = cv2.threshold(norm_mei, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(whisker_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    only_whisker = np.zeros_like(whisker_binary)

    for cnt in contours:
        if cv2.contourArea(cnt) < 15:
            continue
        x,y,w,h = cv2.boundingRect(cnt)
        length = max(w,h)
        width = min(w,h) if min(w,h) > 0 else 1
        aspect_ratio = length / width

        if length > 30 and aspect_ratio > 3.3 and w > h * 1.2:
            cv2.drawContours(only_whisker, [cnt], -1, 255, thickness=cv2.FILLED)

    return combined_ROI, whisker_binary, only_whisker

frame_number = 100
image = np.load("video_raw_data_OPI2757_front.npy")[frame_number]

ROI_orig, whisker_bin, whisker_only = frame_whisker(image)


cv2.imshow('Original', ROI_orig)
cv2.imshow('Whisker binary', whisker_bin)
cv2.imshow('Whisker only', whisker_only)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Overlay on original frame 

#original_frame = image.copy()
#if len(original_frame.shape) == 3:
#    image_gray = cv2.cvtColor(original_frame, cv2.COLOR_BGR2GRAY)
#    original_frame_color = original_frame.copy()
#else:
#    image_gray = original_frame.copy()
#    original_frame_color = cv2.cvtColor(original_frame, cv2.COLOR_GRAY2BGR)

#_, left_whisker = frame_whisker(image_gray[250:800, 0:400])
#_, right_whisker = frame_whisker(image_gray[250:800, 1040:1440])

