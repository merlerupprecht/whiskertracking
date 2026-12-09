class PATHS:
    INPUT = "..."
    OUTPUT = "..."

VIDEO_PATTERN = "*.mp4"

class COMPUTE:
    DEVICE = "auto"
    BATCH = 64

class OUTPUTS:
    # whisker
    TIP_CSV = True                  # required for reach vector 
    TIP_DISTRIBUTION_PLOT = False
    WHITE_PIXEL_RATIO_PLOT = False
    WHISKER_RUN_INFO = True
    WHISKER_VIDEO = True
    OVERLAY_VIDEOS = False
    # wall/
    WALL_EDGE_CSV = True            # required for reach vector
    WALL_PROFILES_NPZ = False
    WALL_VIDEO = True
    # reach/
    IN_REACH_CSV = True
    IN_REACH_EPOCHS_CSV = True