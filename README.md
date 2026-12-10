# Whisker & wall tracking

Head-fixed mice are filmed from the front while two walls move in from the left and the right.
This pipeline runs two **independent** algorithms on the same videos:

- **whisker tracking algorithm**: saves whisker tip coordinates per frame
- **wall tracking algorithm**: saves wall edge coordinates per frame

The outputs of both algorithms are then combined into a **wall-in-reach vector**: for every frame and side, `True` (wall is inside whisker reach), `False` (otherwise). 
This vactor marks when touch is *possible* (a proxy for touch epochs), not every single contact.

---

## 1. Project structure

```
whiskertracking/
├── config/
│   ├── params.py           # parameters
│   ├── paths_local.py      # paths + output files for run on local cumputer
│   └── paths_cluster.py    # paths + output files for run on cluster
├── data/
│   ├── input/              # input videos
│   └── output/<video>/     # results (one folder per video: whisker/, wall/, reach/)
├── src/
│   ├── config.py           # loads params.py + one paths file
│   ├── io.py               # reading/writing
│   ├── whisker.py          # class WhiskerTracker (+ quality score)
│   ├── wall.py             # class WallTracker (GPU if available, else CPU)
│   ├── reach.py            # in-reach vector
│   └── pipeline.py         # process_video(): all analyses for ONE video
├── run_local.py            # run all videos one after another
└── run_cluster.py          # run ONE video (chosen by index) for cluster jobs
```

Only **edit the files in `config/`**. The code in `src/` reads everything from there.

---

## 2. Step by step: running the pipeline

### Step 1: Put the videos into input folder
Put videos to analyse into `data/input/`. Every `*.mp4` file there is processed.

### Step 2: Check the paths (`config/paths_local.py`)
```python
class PATHS:
    INPUT = "data/input"
    OUTPUT = "data/output"
```
### Step 3: Check the parameters and which files are written
Choose the parameters in (`config/params.py`) and which files are written in (`class OUTPUTS` in the paths file).
Every CSV, plot and video has its own switch (`True` / `False`). Overlay videos are slow for long recordings, so they are switched off by default. If `reach` runs, the two CSVs it needs are always written.

### Step 4 – Run
```bash
python run_local.py                                    # all videos in data/input
python run_local.py --video data/input/X.mp4           # only one video
python run_local.py --analysis wall reach              # only one analysis (for "reach" it is only possible if "wall" and "whisker" are already done)
python run_local.py --paths config/paths_cluster.py    # with another paths file
```
---

## 3. Outputs (`data/output/<video>/`)

**Frame numbers** are video frames starting at 0 in all files. Frame 0 has no tips (no previous frame for the motion mask).

### `whisker/`
| File | Content |
|---|---|
| `tips_coordinates.csv` | One row per detected tip: `frame, side, tip_index, x_global, y_global` |
| `filtered_tip_distribution.png` | All tips from all frame plotted after grid density filter => **whisker reach** |
| `white_pixel_ratio.png` | White-pixel ratio per frame and ROI with 4 % threshold |
| `run_info.txt` | **Parameters**, **skipped frames** and the **quality score** (detection, plausible tip count, smoothness, periodicity) |
| `tips_envelope_video.mp4` | **Visualization:** video with detected whiskers (red) and their outer envelope (blue) |

### `wall/`
| File | Content |
|---|---|
| `wall_edge_coordinates.csv` | Wall edge coordinates facing the mouse: `frame, side, y, x`, for every 5th image row, only frames with a wall |
| `wall_profiles.npz` | Edge coordinate in every row (NumPy arrays `left`, `right`, `y`) |
| `wall_overlay_video.mp4` | **Visualization:** video with the tracked wall edge (yellow) |

### `reach/`
| File | Content |
|---|---|
| `object_in_reach.csv` | **Result**: `frame, in_reach_left, in_reach_right, in_reach_any` (True/False) |
| `in_reach_epochs.csv` | Start and end frame of every in-reach period, per side |

---

## 4. How the algorithms work 

**Whisker tracking** (`src/whisker.py`): 
Per side a ROI is choosen, contrast-enhanced (CLAHE) and slightly blurred. Motion is detected by calculating the difference between consecutive frames. This gives a binary motion mask. Gaps along whiskers are closed, and only thin, elongated, roughly horizontal objects that reach the inner margin of the ROI are kept. If more than 4 % of the cleaned mask is still white, the side is skipped for that frame. Then, the tip of each whisker (its outermost original pixel) is saved.

**Wall tracking** (`src/wall.py`):
Every image row (y coordinate) is scanned from the outer image border towards the mouse to search for the first pixel that looks like a wall edge. A bright wall is found by a brightness threshold (55) and the wall edge is definde as the first bright band of at least 15 px. A wall that can be dark is found by the first strong brightness step. The wall is rigid: its fixed shape is the median of the first 300 clear frames with the
wall in view, and per frame only its position is shifted. Also, static phases get one constant position and
moving phases a straight line (constant speed), so the line never jumps.

**Wall-in-reach vector** (`src/reach.py`): 
The whisker reach is defined as the outer envelope of all tips over all frames of the video after the
grid density filter (10 × 10 px cells with ≥ `MIN_HITS` tips). For each frame the wall edge coordinates are compared to this whisker reach. A frame is `True` when the wall edge reaches this envelope in at least one image row. 

---

## 5. Troubleshooting

| Message | Cause / fix |
|---|---|
| `No videos found in …` | Wrong `PATHS.INPUT` or no `*.mp4` files in it |
| `CUDA not available … -> CPU` | CuPy not installed in this environment or no usable GPU; the wall tracking runs on the CPU |
| `reach needs …tips_coordinates.csv` | Run the whisker and wall analyses first (or together with reach) |
| `config has no entry '…'` | A parameter is missing or misspelt in `params.py` |

---

## 6. Running on the cluster

`run_cluster.py` runs the **same pipeline** as `run_local.py`, but for **exactly one video**. So many videos can be processed in parallel at the same time. Which video is processed is given by the video **index** in the sorted list of input videos in `PATHS.INPUT` (stating with 0 for the first video).

Without `--index`, the script takes the index from the SLURM variable `SLURM_ARRAY_TASK_ID`. If it is started
outside a SLURM job without `--index`, it stops with `Video index -1 not in 0..N`.

### Options of `run_cluster.py`
| Option | Meaning |
|---|---|
| `--index i` | process video number `i` (default: `SLURM_ARRAY_TASK_ID`) |
| `--count` | only print the number of videos in `PATHS.INPUT` |
| `--analysis whisker wall reach` | run only one of these analysis (default: `ANALYSIS` in `params.py`) |
| `--paths`, `--params` | other config files (default: `config/paths_cluster.py`, `config/params.py`) |