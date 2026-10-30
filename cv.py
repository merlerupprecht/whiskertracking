import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Ganzen Frame laden & in BGR-Farbbild umwandeln
full_frame = video_array[1000].copy()
if len(full_frame.shape) == 2:  # Falls Graustufen, zu BGR konvertieren
    full_frame_color = cv2.cvtColor(full_frame, cv2.COLOR_GRAY2BGR)
else:
    full_frame_color = full_frame.copy()

# 2. Whisker-Masken getrennt für Links und Rechts verarbeiten
# (Hinweis: Benutze hier deine Einzel-ROI-Funktion oder teile combined_roi auf)
_, left_whiskers = process_whisker_frame(image_gray[250:800, 0:400])
_, right_whiskers = process_whisker_frame(image_gray[250:800, 1040:1440])

# Optional: Linien leicht verdicken für bessere Sichtbarkeit auf großem Bild
kernel = np.ones((3, 3), np.uint8)
left_whiskers = cv2.dilate(left_whiskers, kernel, iterations=1)
right_whiskers = cv2.dilate(right_whiskers, kernel, iterations=1)

# 3. Masken exakt an den ROI-Koordinaten in den vollen Frame einsetzen
# Rot = (0, 0, 255) | Blau = (255, 0, 0)
full_frame_color[250:800, 0:400][left_whiskers == 255] = (0, 0, 255)     # Links rot
full_frame_color[250:800, 1040:1440][right_whiskers == 255] = (0, 0, 255) # Rechts rot

# 4. Anzeigen
plt.figure(figsize=(12, 7))
plt.imshow(cv2.cvtColor(full_frame_color, cv2.COLOR_BGR2RGB))
plt.title("Whisker Overlay auf vollem Frame")
plt.axis('off')
plt.show()