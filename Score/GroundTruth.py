import os
import cv2
import pandas as pd

VIDEO_PATH = "Data/Input_Cut/OPI2757_20261026_1535_S2_B2_frontcam_0_300_cut.mp4"
OUT_CSV = "ground_truth_tips.csv"
START_FRAME = 5200      
NUM_FRAMES = 1000     
MID_X = 720           

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))

if os.path.exists(OUT_CSV):
    df_existing = pd.read_csv(OUT_CSV)
    annotations = {
        f: list(zip(g["x_global"], g["y_global"]))
        for f, g in df_existing.groupby("frame")
    }
else:
    annotations = {}

cap = cv2.VideoCapture(VIDEO_PATH)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
end_frame = min(START_FRAME + NUM_FRAMES, total_frames)

curr_frame = START_FRAME
current_pts = list(annotations.get(curr_frame, []))

def save_all():
    rows = []
    for f_idx in sorted(annotations.keys()):
        left_pts = [p for p in annotations[f_idx] if p[0] < MID_X]
        right_pts = [p for p in annotations[f_idx] if p[0] >= MID_X]
        for idx, (x, y) in enumerate(left_pts):
            rows.append([f_idx, "left", idx, x, y])
        for idx, (x, y) in enumerate(right_pts):
            rows.append([f_idx, "right", idx, x, y])
    pd.DataFrame(rows, columns=["frame", "side", "tip_index", "x_global", "y_global"]).to_csv(OUT_CSV, index=False)

def on_mouse(event, x, y, flags, param):
    global current_pts
    if event == cv2.EVENT_LBUTTONDOWN:
        current_pts.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN and current_pts:
        current_pts.pop()

cv2.namedWindow("Whisker Ground Truth", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Whisker Ground Truth", on_mouse)

while START_FRAME <= curr_frame < end_frame:
    cap.set(cv2.CAP_PROP_POS_FRAMES, curr_frame)
    ret, frame = cap.read()
    if not ret:
        break

    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_clahe = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)


    while True:
        disp = frame_clahe.copy()
        cv2.rectangle(disp, (0, 240), (360, 820), (100, 100, 100), 1)
        cv2.rectangle(disp, (1080, 240), (1440, 820), (100, 100, 100), 1)

        for (px, py) in current_pts:
            color = (255, 150, 0) if px < MID_X else (0, 165, 255)
            cv2.circle(disp, (px, py), 4, color, -1)

        cv2.putText(disp, f"Frame: {curr_frame}/{end_frame-1} | Points: {len(current_pts)} | [SPACE]=Next [B]=Back [ESC]=Save",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.imshow("Whisker Ground Truth", disp)

        key = cv2.waitKey(20) & 0xFF
        if key in (32, ord('n')): 
            annotations[curr_frame] = list(current_pts)
            curr_frame += 1
            current_pts = list(annotations.get(curr_frame, []))
            break
        elif key == ord('b') and curr_frame > START_FRAME:
            annotations[curr_frame] = list(current_pts)
            curr_frame -= 1
            current_pts = list(annotations.get(curr_frame, []))
            break
        elif key in (27, ord('s')):
            annotations[curr_frame] = list(current_pts)
            save_all()
            cap.release()
            cv2.destroyAllWindows()
            print(f"Saved as {OUT_CSV}")
            raise SystemExit

save_all()
cap.release()
cv2.destroyAllWindows()
print(f"Done, saved in {OUT_CSV}")