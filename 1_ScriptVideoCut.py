# ffmpeg only wrapper library
# subprocess lets you run external commands 
import imageio_ffmpeg
import subprocess

input_path = "c:/Code/DeepLabCut/Projects/Results-2026-11-11/OPI2756_20261027_1357_S3_H1_frontcam_left/OPI2756_20261027_1357_S3_H1_frontcam_leftDLC_Resnet50_WhiskertrackingNov11shuffle1_snapshot_best-110_filtered_p60_labeled.mp4"
output_path = "c:/Code/DeepLabCut/Projects/Results-2026-11-11/OPI2756_20261027_1357_S3_H1_frontcam_left/OPI2756_20261027_1357_S3_H1_frontcam_leftDLC_Resnet50_WhiskertrackingNov11shuffle1_snapshot_best-110_filtered_p60_labeled_10_20_cut.mp4"

# start and endtime in seconds
start_sec = 10
ende_sec = 20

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