class PATHS:
    INPUT = "data/input"
    OUTPUT = "data/output"

VIDEO_PATTERN = "*.mp4"

class COMPUTE:
    DEVICE = "auto"         #"auto", "cuda", "cpu"
    BATCH = 64

class OUTPUTS:
    # whisker
    TIPS_CSV = True                  
    TIP_DISTRIBUTION_PLOT = False
    WHITE_PIXEL_RATIO_PLOT = False
    WHISKER_RUN_INFO = True
    WHISKER_VIDEO = True
    OVERLAY_VIDEOS = False
    # wall
    WALL_EDGE_CSV = True           
    WALL_PROFILES_NPZ = False
    WALL_VIDEO = True
    # reach                         # requires TIPS_CSV and WALL_EDGE_CSV
    IN_REACH_CSV = True
    IN_REACH_EPOCHS_CSV = True