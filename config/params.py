ANALYSIS = ["whisker", "wall", "reach"]
OVERWRITE = True       #false: skip a step if its output already exists

class ROIS:
    WHISKER = dict(y=[240,820], left_x=[0,360], right_x=[1080,1440])
    WALL = dict(y=[240,820], left_x=[0,600], right_x=[840,1440])

class COLORS:
    WHISKER_OVERLAY = [0, 0, 255]
    ENVELOPE = [255, 0, 0]
    WALL_LINE = [0, 255, 255]

class WHISKER:
    MOTION_THRESHOLD = 6
    MAX_GAP = 20
    INNER_MARGIN = 25
    MAX_COMPONENT_THICKNESS = 15
    MIN_ASPECT_RATIO = 1.5
    MAX_WHITE_RATIO = 0.04
    MIN_AREA = 10
    CLAHE_CLIP = 3
    CLAHE_TILE = 8
    SCORE_BAND_HZ = [3, 25]
    SCORE_N_TIPS = [2, 10]

class GRID_FILTER:
    BIN_SIZE = 10
    MIN_HITS = 100

class WALL:
    EDGE_MODE = {"left": "gradient", "right": "bright"}
    BRIGHT_TH = 55
    MIN_RUN = 15
    GRAD_TH = 12
    STEP = 6
    REFINE = 30
    MIN_LEVEL = 8
    MAX_JUMP = 20
    START_ROWS = 0.85
    START_FRAMES = 10
    SHAPE_FRAMES = 300
    MIN_SHIFT_ROWS = 0.2
    MIN_WIDTH = 70
    MOVE_WIN = 51
    STATIC_BAND = 10
    MIN_STATIC = 100
    MIN_DRIVE = 20
    DRIVE_TOL = 10
    MERGE_GAP = 5
    MOTION_CORRECTION = False
    MOTION_TH = 8
    MOTION_Q = 0.002
    MOTION_TOL = 5
    CSV_Y_STEP = 5

class REACH:
    MIN_ROWS = 1