import os
import glob
import shutil
import subprocess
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

_ENCODER = None   

def _find_encoder():
    global _ENCODER
    if _ENCODER is None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            _ENCODER = ("opencv", None)
        else:
            test = subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
            _ENCODER = ("nvenc" if test.returncode == 0 else "ffmpeg_cpu", ffmpeg)
    return _ENCODER

class VideoWriter:
    def __init__(self, path, fps, width, height):
        self.mode, ffmpeg = _find_encoder()
        self.proc = self.cv_writer = None
        if self.mode == "opencv":
            self.cv_writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        else:
            codec = (["-c:v", "h264_nvenc", "-preset", "fast", "-cq", "20"] if self.mode == "nvenc" else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20"])
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-", *codec, "-pix_fmt", "yuv420p", path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        if self.proc is not None:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv_writer.write(frame)

    def release(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.cv_writer is not None:
            self.cv_writer.release()

def video_writer(path, fps, width, height):
    return VideoWriter(path, fps, width, height)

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