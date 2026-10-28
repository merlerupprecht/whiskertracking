# moviepy uses ffmpeg in the backgound 
# uv add moviepy in terminal
from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_subclip

# select start and end time in seconds
start_sec = 10
ende_sec = 20

# ffmpeg_extract_subclip (input file, start time, end time, output file) => saves output video
ffmpeg_extract_subclip(
    "c:/Users/andreas/Documents/Neuroscience 2026/Labrotation/Urlaubsvideo.mp4", 
    start_sec, 
    ende_sec, 
    outputfile="c:/Users/andreas/Documents/Neuroscience 2026/Labrotation/Urlaubsvideo_cut.mp4"
)
# error => requires different python version (3.12) => uv python pin 3.12