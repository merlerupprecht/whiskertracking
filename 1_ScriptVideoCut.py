# ffmpeg only wrapper library
# subprocess lets you run external commands 
import imageio_ffmpeg
import subprocess

input_path = "Data/Tests/Cluster/Results0112/output/OPI2757_20261029/OPI2757_20261029_1149_S5_Sc1_frontcam/wall_overlay_video.mp4"
output_path = "Data/Output_presentation/wall_overlay_video_257_262_cut.mp4"

# start and endtime in seconds
start_sec = 257
ende_sec = 262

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