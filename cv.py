# ask for framerate 
import cv2

video = cv2.VideoCapture("Data/Input_Cut/OPI2756_20261027_1357_S3_H1_frontcam_840_843_cut.mp4") # oder .avi
fps = video.get(cv2.CAP_PROP_FPS)
print("Original FPS:", fps)
video.release()

#import cv2

#video_path = "Data/Input_Videos/OPI2757_20261026_1535_S2_B2_frontcam.mp4"
#cap = cv2.VideoCapture(video_path)

# FourCC Code auslesen
#fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
#fourcc_str = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])

#print("Video Codec (FourCC):", fourcc_str)
#cap.release()