# ffmpeg only wrapper library
# subprocess lets you run external commands 
import imageio_ffmpeg
import subprocess

input_path = "c:/Code/Test/OPI2661_20251007_1600_S8_P2_topcam.mp4"
output_path = "c:/Code/Test/OPI2661_20251007_1600_S8_P2_topcam_cut.mp4"
# neue Videos
# q:/JosephineTimm/fuerMerle/OPI2757_20261026_1535_S2_B2_frontcam.mp4
# q:/JosephineTimm/fuerMerle/OPI2757_20261026_1535_S2_B2_topcam.mp4

# start and endtime in seconds
start_sec = 10
ende_sec = 30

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
# error => requires different python version (3.12) => uv python pin 3.12