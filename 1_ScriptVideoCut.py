# ffmpeg only wrapper library
# subprocess lets you run external commands 
import imageio_ffmpeg
import subprocess

input_path = "Data/Input_Video/OPI2756_20261027_1357_S3_H1_frontcam.mp4"
output_path = "Data/Input_Cut/OPI2756_20261027_1357_S3_H1_frontcam_1000_1005_cut.mp4"

# start and endtime in seconds
start_sec = 1000
ende_sec = 1005

# imageio_ffmpeg is the python package 
# "." = "look inside of" to find specific function
# specific function in the package: get_ffmpeg_exe()
ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

# run external programm => needs to know which program to execute => ffmpeg_exe variable
subprocess.run([
    ffmpeg_exe,"-y",                   
    "-ss", str(start_sec),
    "-to", str(ende_sec),
    "-i", input_path,
    "-c", "copy",           
    output_path])