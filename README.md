# Whisker & wall tracking

Head-fixed mice are filmed from the front while walls drive in from the left and the right.
This pipeline runs two **independent** algorithms on the same videos:

- a **whisker tracking** algorithm that saves the whisker tip coordinates per frame, and
- a **wall tracking** algorithm that saves the wall edge coordinates per frame.

Their outputs are then combined into a **wall-in-reach vector**: for every frame and side, `True` while the
wall is inside the whisker reach, `False` otherwise. It marks when touch is *possible* (a proxy for touch epochs),
not every single contact.

```
            ┌──► whisker ──► tips_coordinates.csv ─────┐
  video  ───┤                                          ├──► reach ──► object_in_reach.csv (True/False)
            └──► wall    ──► wall_edge_coordinates.csv ┘
```

---

## 1. Project structure

```
whiskertracking/
├── config/
│   ├── params.py           # all parameters (shared by every computer)
│   ├── paths_local.py      # this computer: folders, CPU/GPU, which files are written
│   └── paths_cluster.py    # the same for the cluster
├── data/
│   ├── raw/                # original recordings (never changed)
│   ├── input/              # videos the pipeline runs on
│   └── output/<video>/     # results, one folder per video: whisker/, wall/, reach/
├── src/
│   ├── config.py           # loads params.py + one paths file
│   ├── io.py               # reading/writing only (videos, CSVs, folders, video encoder)
│   ├── whisker.py          # class WhiskerTracker (+ quality score)
│   ├── wall.py             # class WallTracker (GPU if available, else CPU)
│   ├── reach.py            # wall-in-reach vector
│   └── pipeline.py         # process_video(): all analyses for ONE video
├── run_local.py            # run all videos one after another
├── run_cluster.py          # run ONE video (chosen by index) – for cluster jobs
├── submit_cluster.sh       # optional: submits all videos as a SLURM job array
└── requirements.txt
```

You only ever **edit the files in `config/`**. The code in `src/` reads everything from there.

---

## 2. Setup (once per computer)

1. Create / activate a Python environment in the project folder and install the packages:
   ```bash
   uv venv && source .venv/bin/activate        # or: python -m venv .venv
   uv pip install -r requirements.txt          # or: pip install -r requirements.txt
   ```
2. **Optional – GPU for the wall tracking** (NVIDIA only). Check the CUDA version with `nvidia-smi`, then:
   ```bash
   uv pip install cupy-cuda12x                 # cupy-cuda11x for CUDA 11
   ```
   Without CuPy the wall tracking simply runs on the CPU (same results).
3. **Optional – fast overlay videos**: if `ffmpeg` is installed, videos are encoded with ffmpeg
   (on an NVIDIA GPU with NVENC, which is much faster). Without ffmpeg, OpenCV is used.

---

## 3. Step by step: running the pipeline

### Step 1 – Put the videos into the input folder
Copy (or cut) the videos to analyse into `data/input/`. Every `*.mp4` file there is processed.
Keep the original recordings in `data/raw/`.

### Step 2 – Check the paths (`config/paths_local.py`)
```python
class PATHS:
    RAW = "data/raw"
    INPUT = "data/input"
    OUTPUT = "data/output"
```
Relative paths are relative to the project folder. On another computer only this file changes.

### Step 3 – Check the parameters (`config/params.py`)
All values are written as `NAME = value`, grouped in classes (`class WALL:` …). The most important ones:

| Parameter | Meaning |
|---|---|
| `ANALYSES` | which analyses run: `["whisker", "wall", "reach"]` |
| `ROIS` | image regions of the whisker tips and of the walls |
| `WHISKER.MOTION_THRESHOLD` | grey-level change between frames that counts as motion |
| `GRID_FILTER.MIN_HITS` | tips per 10 × 10 px cell needed for the reach; **scale with video length** (e.g. 30 for short clips, ~100 for 20-min sessions) |
| `WALL.EDGE_MODE` | `"bright"` (wall always bright: threshold) or `"gradient"` (can be dark: brightness step), per side |
| `WALL.STATIC_BAND`, `WALL.MERGE_GAP` | how a standing wall is recognised (lower values separate small driving steps) |

### Step 4 – Choose which files are written (`class OUTPUTS` in the paths file)
Every CSV, plot and video has its own switch (`True` / `False`). Overlay videos are slow for long
recordings, so they are switched off on the cluster by default. If `reach` runs, the two CSVs it needs are
always written.

### Step 5 – Run
```bash
python run_local.py                                    # all videos in data/input, all ANALYSES
python run_local.py --video data/input/X.mp4           # only one video
python run_local.py --analyses wall reach              # only these analyses (e.g. after changing wall parameters)
python run_local.py --paths config/paths_cluster.py    # same, but with another paths file
```
The terminal shows each video, each analysis and its run time.

### Step 6 – Check the results
Look at the overlay videos (`tips_envelope_video.mp4`, `wall_overlay_video.mp4`) and the plots before using the CSVs.

---

## 4. Outputs (`data/output/<video>/`)

**Frame numbers** are video frames starting at 0 in all files. Frame 0 has no tips (no previous frame for the motion mask).

### `whisker/`
| File | Content |
|---|---|
| `tips_coordinates.csv` | one row per detected tip: `frame, side, tip_index, x_global, y_global` (image pixels) |
| `filtered_tip_distribution.png` | all tips of the video after the grid density filter |
| `white_pixel_ratio.png` | white-pixel ratio per frame and the 4 % threshold (frames above are skipped for that side) |
| `run_info.txt` | parameters, skipped frames and the **quality score** (detection, plausible tip count, smoothness, periodicity) |
| `tips_envelope_video.mp4` | video with detected whiskers (red) and their outer envelope (blue) |

### `wall/`
| File | Content |
|---|---|
| `wall_edge_coordinates.csv` | wall edge facing the mouse: `frame, side, y, x`, every 5th image row, only frames with a wall |
| `wall_profiles.npz` | optional: the edge in every row (NumPy arrays `left`, `right`, `y`) |
| `wall_overlay_video.mp4` | video with the tracked wall edge (yellow) |

### `reach/`
| File | Content |
|---|---|
| `object_in_reach.csv` | **the result**: `frame, in_reach_left, in_reach_right, in_reach_any` (True/False) |
| `in_reach_epochs.csv` | start and end frame of every in-reach period, per side |

---

## 5. How the algorithms work (short)

**Whisker tracking** (`src/whisker.py`): per side, the ROI is contrast-enhanced (CLAHE) and slightly blurred;
the difference to the previous frame gives a motion mask. Gaps along whiskers are closed, and only thin, elongated,
roughly horizontal objects that reach the face are kept (stage 1). If more than 4 % of the cleaned mask is still white,
the side is skipped for that frame (stage 2). The tip of each whisker is its outermost pixel.

**Wall tracking** (`src/wall.py`): every image row is scanned from the outer image border towards the mouse.
A bright wall is found by a brightness threshold (inner end of the first bright band ≥ 15 px), a wall that can be dark
by the first strong brightness step. The wall is rigid: its shape is the median of the first 300 clear frames with the
wall in view, and per frame only its position is updated. Afterwards, standing phases get one constant position and
driving phases a straight line (constant speed), so the line never jumps.

**Wall-in-reach vector** (`src/reach.py`): the whisker reach is the outer envelope of all tips of the video after the
grid density filter (10 × 10 px cells with ≥ `MIN_HITS` tips): per 10-px row, the outermost remaining tip. A frame is
`True` when the wall edge reaches this envelope in at least one row. Every frame gets a value (no gaps):
it depends only on the wall position in that frame and the fixed reach of the video.

---

## 6. Running on the cluster

The algorithms are the same as locally; only the paths file and the way videos are started differ.

- **Cluster without a job system** (you log in and start Python directly):
  ```bash
  python run_local.py --paths config/paths_cluster.py
  ```
- **Cluster with SLURM** (`sbatch`, `squeue`): adapt the `#SBATCH` lines and the environment part in
  `submit_cluster.sh`, then
  ```bash
  bash submit_cluster.sh        # one job per video, running in parallel
  squeue -u $USER               # see running / waiting jobs
  ```
  Each job runs `python run_cluster.py`, which picks its video by `SLURM_ARRAY_TASK_ID`.
  A single video can be started with `python run_cluster.py --index 3`.

Set the cluster folders in `config/paths_cluster.py` first.

---

## 7. Troubleshooting

| Message | Cause / fix |
|---|---|
| `No videos found in …` | wrong `PATHS.INPUT` or no `*.mp4` files in it |
| `CUDA not available … -> CPU` | CuPy not installed in this environment or no usable GPU; the wall tracking runs on the CPU (same results, slower) |
| `reach needs …tips_coordinates.csv` | run the whisker and wall analyses first (or together with reach) |
| `config has no entry '…'` | a parameter is missing or misspelt in `params.py` / the paths file (names must be UPPERCASE) |
| Wall line slightly inside the dark wall | lower `WALL.REFINE` (e.g. 20), then `WALL.GRAD_TH`; change one value at a time |
| In-reach starts too early | reach too large: increase `GRID_FILTER.MIN_HITS` |