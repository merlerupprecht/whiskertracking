# Analysis that are run for every video. Whisker + wall tracking are independent of each other, reach needs the results of both.
ANALYSIS = ["whisker", "wall", "reach"]
# True: all selected analysis are recomputed. False: an analysis is skipped when its main csv file already exists.
OVERWRITE = True

# Regions of interest in image pixels, given as [start, end] (start included, end excluded).
class ROIS: 
    WHISKER = dict(y=[240,820], left_x=[0,360], right_x=[1080,1440])
    WALL = dict(y=[240,820], left_x=[0,600], right_x=[840,1440])

# colors of the overlay videos in BGR order
class COLORS:
    WHISKER_OVERLAY = [0, 0, 255]
    ENVELOPE = [255, 0, 0]
    WALL_LINE = [0, 255, 255]

class WHISKER:
    MOTION_THRESHOLD = 6            # Minimum change in gray value between two consecutive frames for a pixel to count as moving
    MAX_GAP = 20                    # Max. horizontal gap (px) that is closed along a whisker => interrupted whiskers are joined into one component
    INNER_MARGIN = 25               # a component only conts as a whisker if it reaches within this many px of the inner ROI border
    MAX_COMPONENT_THICKNESS = 15    # max. horizontal mean thickness of a component (area/width in px)
    MIN_ASPECT_RATIO = 1.5          # a component must be at least this many times wider than it is high => only horizontally elongated structures are kept 
    MAX_WHITE_RATIO = 0.04          # max share of white pixels in the cleaned mask of one side (0.04 = 4 %). If exceeded => frame is discarded for that side
    MIN_AREA = 10                   # min size (px) of a component (smaller => noise)
    CLAHE_CLIP = 3                  # clip limit of the CLAHE contrast enhancement. Higher values give stronger local contrast but amplify noise
    CLAHE_TILE = 8                  # number of tiles per image axis for CLAHE (8 = 8×8 tiles), in which the contrast is adjusted separately
    SCORE_BAND_HZ = [3, 25]         # frequency range (Hz) of whisking (for quality score)
    SCORE_N_TIPS = [2, 10]          # plausible number of tips per side and frame (for quality score)

#Used for tip distriution plot and for whisker reach
class GRID_FILTER:
    BIN_SIZE = 10                   # size (px) of grid cells into which the image is divided
    MIN_HITS = 100                  # min number of tips in a grid cell to be kept

class WALL:
    EDGE_MODE = {"left": "gradient", "right": "bright"} # Edge detection method per side: "bright" (bright wall, clearly brighter than background), "gradient" (dark wall)
    BRIGHT_TH = 55              # Bright mode: min gray value of a px to count as wall
    MIN_RUN = 15                # bright mode: min width (px) of a bright band to count as wall
    GRAD_TH = 12                # Gradient mode: min brightness step that counts as a possible wall edge
    STEP = 6                    # Gradient mode: the brightness step is measured between two points 2 × STEP px apart
    REFINE = 30                 # gradient mode: after 1st step above grad_th => edge is moved to the strongest step within this many px
    MIN_LEVEL = 8               # gradient mode: min brightness just inside the edge
    MAX_JUMP = 20               # gradient mode: max deviation (px) of the edge in one row from the predicted position (shape + offset) for that row to count as matching
    START_ROWS = 0.85           # Share of rows (85 %) in which an edge must be found for a frame to count as "clear". Only clear frames can start the tracking or refine the wall shape
    START_FRAMES = 10           # Number of consecutive clear frames required before a wall is (re)started
    SHAPE_FRAMES = 300          # Number of clear frames from which the wall shape is estimated (median)
    MIN_SHIFT_ROWS = 0.2        # min share of rows that must match the known shape for the offset to be updated
    MIN_WIDTH = 50              # min distance (px) of the wall from the image border for the wall to count as present. Walls that only slightly enter the image are ignored
    MOVE_WIN = 51               # window (frames) of the median filter applied to the offset before static phases are searched
    STATIC_BAND = 10            # A phase counts as static while the wall position stays within ±STATIC_BAND px
    MIN_STATIC = 100            # min length (frames) of a static phase
    MIN_DRIVE = 20              # min number of tracked frames in a driving phase for a straight line to be fitted. Shorter phases are left unchanged.
    DRIVE_TOL = 10              # Min tolerance (px) for outliers in the line fit. Points further from the line than this, or three times the median deviation if that is larger, are excluded from the next fit iteration
    MERGE_GAP = 5               # Static phases separated by fewer than this many frames are merged into one
    MOTION_CORRECTION = False   # True: the static position of a dark wall is corrected using whisker motion
    MOTION_TH = 6               # Motion correction: min change in gray value for a pixel to count as moving
    MOTION_Q = 0.002            # Motion correction: quantile of the motion position over the static phase that is used as the outermost whisker position (0.2 %)
    MOTION_TOL = 5              # Motion correction: the edge is only corrected if the whiskers move more than this many px beyond it
    CSV_Y_STEP = 5              # wall edge is written to the CSV only in every n-th image row to keep the file small

class REACH:
    MIN_ROWS = 1      # Min number of grid rows in which the wall must lie at or within the whisker reach for a frame to be marked as in reach