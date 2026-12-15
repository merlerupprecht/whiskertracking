"""
Handles all input and output of the pipeline: 
Finding and reading videos, writing overlay videos, reading and writing CSV files and creating output folders. 
No analysis is done here. Video writing automatically uses the fastest available encoder (NVIDIA GPU, ffmpeg on the CPU, or OpenCV).
"""
import os
import glob
import shutil
import subprocess
import cv2
import pandas as pd


def list_videos(folder, pattern="*.mp4"):
    '''
    This function sorts all videos in the input folder by name. To ensure the same video order on every computer.
    '''
    return sorted(glob.glob(os.path.join(folder, pattern)))

def video_name(video_path):
    '''
    This function returns the file name of a video. Used to name the output folders and plot titles.
    '''
    return os.path.splitext(os.path.basename(video_path))[0]

def video_info(video_path):
    '''
    Reads the frame rate, width, height, number of frames of a video.
    '''
    cap = cv2.VideoCapture(video_path)
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS), width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info

def iter_frames(video_path):
    '''
    Reads a video frame by frame from the start and yields the frame index together with the frame.
    '''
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
    '''
    This function checks once per run which video encoder is available: NVENC on an NVIDIA GPU, ffmpeg with libx264 on the CPU, or OpenCV as a fallback. 
    The result is stored so the test runs only once.
    '''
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
    '''
    This class writes BGR frames to an mp4 file using the encoder chosen by _find_encoder().
    '''
    def __init__(self, path, fps, width, height):
        '''
        Opens the output video. Depending on the encoder it starts an ffmpeg process that receives the frames as raw data, or it creates an OpenCV writer.
        '''
        self.mode, ffmpeg = _find_encoder()
        self.proc = self.cv_writer = None
        if self.mode == "opencv":
            self.cv_writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        else:
            codec = (["-c:v", "h264_nvenc", "-preset", "fast", "-cq", "20"] if self.mode == "nvenc" else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20"])
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-", *codec, "-pix_fmt", "yuv420p", path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        '''
        This function appends one frame to the video.
        '''
        if self.proc is not None:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv_writer.write(frame)

    def release(self):
        '''
        This function closes the video file and waits until enconding is finished.
        '''
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.cv_writer is not None:
            self.cv_writer.release()

def video_writer(path, fps, width, height):
    '''
    This funciton is a shortcut that creates and returns a VideoWriter.
    '''
    return VideoWriter(path, fps, width, height)

def step_folder(output_root, video_path, step):
    '''
    This function returns the output folder of one analysis step for one video and creates it if it doesn't exist yet.
    '''
    folder = os.path.join(output_root, video_name(video_path), step)
    os.makedirs(folder, exist_ok=True)
    return folder

def read_csv(path):
    '''
    This function reads a csv file into a data frame.
    '''
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if "side" in df.columns:
        df["side"] = df["side"].astype(str).str.strip().str.lower()
    return df

def write_csv(df, path):
    '''
    This function saves a data frame as a csv file without the index column + returns the file path.
    '''
    df.to_csv(path, index=False)
    return path