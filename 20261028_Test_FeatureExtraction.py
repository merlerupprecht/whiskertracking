# determine pixel intensity of feature
import matplotlib.pyplot as plt
import numpy as np
import cv2

video_array = np.load("video_raw_data.npy")
frame_10 = video_array[10].copy()
height, width = frame_10.shape[:2]

plt.figure(figsize=(10,8))
plt.imshow(frame_10, cmap='gray')

plt.colorbar(label="Brightness")

plt.axis('on')
step = 20
plt.xticks(np.arange(0, width, step), rotation=90)
plt.yticks(np.arange(0, height, step))
plt.grid(True, color='red', alpha=0.5)
plt.show()

# intensity y=420, x=680
def get_intensity(x,y, img=video_array[10]):
    val = img[y,x]
    print(f"Coordinate (X={x}), (Y={y}) => Brightness: {val}")
    return val

get_intensity(680,420)















# mark features with intensities around [59,59,59] with tolerance of 10
target_value = 59
tolerance = 10
lower_bound = max(0, target_value - tolerance)
upper_bound = min(255, target_value + tolerance)

mask = cv2.inRange(frame_10, lower_bound, upper_bound)

if frame_10.ndim == 2:
    frame_color = cv2.cvtColor(frame_10, cv2.COLOR_GRAY2BGR)
else:
    frame_color = frame_10.copy()

frame_color[mask==255] = [0,0,255] # red color

plt.figure(figsize=(10,8))
plt.imshow(cv2.cvtColor(frame_color, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()

