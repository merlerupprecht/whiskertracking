# ask for framerate 
import cv2

video = cv2.VideoCapture("Data/Input_Videos/OPI2757_20261026_1535_S2_B2_frontcam_cut.mp4") # oder .avi
fps = video.get(cv2.CAP_PROP_FPS)
print("Original FPS:", fps)
video.release()

