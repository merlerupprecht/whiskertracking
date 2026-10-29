# cut video
import imageio_ffmpeg
import subprocess
from pathlib import Path

def cut_video(input_path: Path, output_path: Path, start_sec: float, end_sec: float):
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,"-y",                   
            "-ss", str(start_sec),
            "-to", str(ende_sec),
            "-i", str(input_path),
            "-c", "copy",
            str(output_path)
    ]
subprocess.run(cmd)

# decode video into frames

