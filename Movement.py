import os
import glob
import cv2
import numpy as np

# 1. Pfade definieren
input_folder = "Data/Cut"
output_folder = "Data"
os.makedirs(output_folder, exist_ok=True)

# 2. Videos verarbeiten
input_videos = []
for ext in ("*.mp4"):
    input_videos.extend(glob.glob(os.path.join(input_folder, ext)))

for video_path in input_videos:
    filename = os.path.basename(video_path)
    output_path = os.path.join(output_folder, f"motion_{filename}")
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Erstes Frame einlesen
    ret, prev_frame = cap.read()
    if not ret:
        continue
    
    # In Graustufen umwandeln und leicht weichzeichnen (reduziert Kamera-Rauschen)
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.GaussianBlur(prev_gray, (5, 5), 0)
    
    print(f"Berechne Bewegung für: {filename}...")
    
    while cap.isOpened():
        ret, current_frame = cap.read()
        if not ret:
            break
        
        # Aktuelles Frame aufbereiten
        current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        current_gray = cv2.GaussianBlur(current_gray, (5, 5), 0)
        
        # Differenz zwischen zwei aufeinanderfolgenden Bildrahmen berechnen
        frame_diff = cv2.absdiff(current_gray, prev_gray)
        
        # Schwellenwert (Threshold) anwenden: Alles was sich bewegt wird weiß, der Rest schwarz
        # Den Wert '15' kannst du anpassen (kleiner = empfindlicher für feine Whisker)
        _, motion_mask = cv2.threshold(frame_diff, 15, 255, cv2.THRESH_BINARY)
        
        # Das Referenzframe für die nächste Schleife aktualisieren
        prev_gray = current_gray
        
        # Zur Visualisierung wieder in 3-Kanal BGR konvertieren
        motion_bgr = cv2.cvtColor(motion_mask, cv2.COLOR_GRAY2BGR)
        out.write(motion_bgr)
        
    cap.release()
    out.release()
    print(f"--> Bewegungs-Maske gespeichert: {output_path}")

print("\n--- Bewegungserkennung abgeschlossen! ---")