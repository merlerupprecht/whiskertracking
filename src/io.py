import os
import glob
import cv2
import pandas as pd


def list_videos(folder, pattern="*.mp4"):
    return sorted(glob.glob(os.path.join(folder, pattern)))

def video_name(video_path):
    return os.path.splitext(os.path.basename(video_path))[0]

def video_info(video_path):
    cap = cv2.VideoCapture(video_path)
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info

def iter_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield idx, frame
        idx += 1
    cap.release()

def video_writer(path, fps, width, height):
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

def step_folder(output_root, video_path, step):
    folder = os.path.join(output_root, video_name(video_path), step)
    os.makedirs(folder, exist_ok=True)
    return folder

def read_csv(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if "side" in df.columns:
        df["side"] = df["side"].astype(str).str.strip().str.lower()
    return df

def write_csv(df, path):
    df.to_csv(path, index=False)
    return path