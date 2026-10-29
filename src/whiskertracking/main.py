from pathlib import Path
from config.video_paths import VIDEO_PATHS
from src.video_processing import cut_video

input_video = VIDEO_PATHS["###"]

# cut video
OUTPUT_DIR = Path("q:/JosephineTimm/fuerMerle/Cut")

def main():
    output_video = OUTPUT_DIR/f"{input_video.stem}_cut{input_video.suffix}"
    cut_video(
        input_path=input_video,
        output_path=output_video,
        start_sec=10,
        end_sec=30
    )
if __name__ == "__main__":
    main()