class PATHS:
    INPUT = "/lustre/scratch/data/<user>-<workspace-name>/videos"   # e.g. "/lustre/scratch/data/s14berli_hpc-whiskertracking/videos"
    OUTPUT = "/lustre/scratch/data/<user>-<workspace-name>/output"  # e.g. "/lustre/scratch/data/s14berli_hpc-whiskertracking/output"

VIDEO_PATTERN = "*.mp4"

class COMPUTE:
    DEVICE = "auto"         #"auto", "cuda", "cpu"
    BATCH = 128

class OUTPUTS:
    # whisker
    TIPS_CSV = True             
    TIP_DISTRIBUTION_PLOT = False
    WHITE_PIXEL_RATIO_PLOT = False
    WHISKER_RUN_INFO = True
    WHISKER_VIDEO = False
    # wall
    WALL_EDGE_CSV = True        
    WALL_PROFILES_NPZ = False
    WALL_VIDEO = False
    # reach                     # requires TIPS_CSV and WALL_EDGE_CSV
    IN_REACH_CSV = True
    IN_REACH_EPOCHS_CSV = True