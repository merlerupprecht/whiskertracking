# Whisker & wall tracking

Head-fixed mice are filmed from the front while two walls move in from the left and the right.
This pipeline runs two **independent** algorithms on the same videos:

- **whisker tracking algorithm**: saves whisker tip coordinates per frame
- **wall tracking algorithm**: saves wall edge coordinates per frame

The outputs of both algorithms are then combined into a **wall-in-reach vector**: for every frame and side, `True` (wall is inside whisker reach), `False` (otherwise). 
This vector marks when touch is *possible* (a proxy for touch epochs), not every single contact.

---

## 1. Project structure

```
whiskertracking/
├── config/
│   ├── params.py           # parameters
│   ├── paths_local.py      # paths + output files for run on local computer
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
├── .python-version         # Python version of the project (read by uv)
├── pyproject.toml          # project info and required Python packages
├── run_local.py            # run all videos one after another
├── run_cluster.py          # run ONE video (chosen by index) for cluster jobs
├── submit_cluster.sh       # SLURM job script: one job per video on the cluster (see section 6)
└── uv.lock                 # exact versions of all packages (created by uv, do not edit)
```

Only **edit the files in `config/`**. The code in `src/` reads everything from there.

---

## 2. Step by step: running the pipeline

### Step 0: Setup
Requires git and uv (https://docs.astral.sh/uv/).
```
git clone https://github.com/merlerupprecht/whiskertracking.git
cd whiskertracking
uv sync
```

### Step 1: Put the videos into input folder
Put videos to analyse into `data/input/`. Every `*.mp4` file there is processed.

### Step 2: Check the paths (`config/paths_local.py`)
```python
class PATHS:
    INPUT = "data/input"
    OUTPUT = "data/output"
```
### Step 3: Check the parameters and which files are written
Choose the parameters in `config/params.py` and which files are written in `class OUTPUTS` of the paths file.
Every CSV, plot and video has its own switch (`True` / `False`). Overlay videos are slow for long recordings, so they are switched off by default for the cluster run. If `reach` runs, the two CSVs it needs are always written.

### Step 4: Run
```bash
uv run python run_local.py                                    # all videos in data/input
uv run python run_local.py --video data/input/X.mp4           # only one video
uv run python run_local.py --analysis wall reach              # only selected analysis (for "reach" it is only possible if "wall" and "whisker" are already done)
uv run python run_local.py --paths config/paths_cluster.py    # with another paths file
```
---

## 3. Outputs (`data/output/<video>/`)

**Frame numbers** are video frames starting at 0 in all files. Frame 0 has no tips (no previous frame for the motion mask).

### `whisker/`
| File | Content |
|---|---|
| `tips_coordinates.csv` | One row per detected tip: `frame, side, tip_index, x_global, y_global` |
| `filtered_tip_distribution.png` | All tips from all frames plotted after grid density filter => **whisker reach** |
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
Per side a ROI is chosen, contrast-enhanced (CLAHE) and slightly blurred. Motion is detected by calculating the difference between consecutive frames. This gives a binary motion mask. Gaps along whiskers are closed, and only thin, elongated, roughly horizontal objects that reach the inner margin of the ROI are kept. If more than 4 % of the cleaned mask is still white, the side is skipped for that frame. Then, the tip of each whisker (its outermost original pixel) is saved.

**Wall tracking** (`src/wall.py`):
Every image row (y coordinate) is scanned from the outer image border towards the mouse to search for the first pixel that looks like a wall edge. A bright wall is found by a brightness threshold (55) and the wall edge is defined as the first bright band of at least 15 px. A wall that can be dark is found by the first strong brightness step. The wall is rigid: its fixed shape is the median of the first 300 clear frames with the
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

`run_cluster.py` runs the **same pipeline** as `run_local.py`, but for **exactly one video** and with `config/paths_cluster.py`. The job script `submit_cluster.sh` starts one SLURM job per video. So many videos can be processed in parallel at the same time. Which video is processed is given by the video **index** in the sorted list of input videos in `PATHS.INPUT` (starting with 0 for the first video).

Without `--index`, the script takes the index from the SLURM variable `SLURM_ARRAY_TASK_ID`. If it is started
outside a SLURM job without `--index`, it stops with `Video index -1 not in 0..N`.

### 6.1 Once: get the code and the environment

```bash
ssh <user>@marvin.hpc.uni-bonn.de        
cd ~
git clone https://github.com/merlerupprecht/whiskertracking.git
cd whiskertracking

# uv (if not available yet): installs into ~/.local/bin
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

module load CUDA
uv sync --extra gpu                           # installs the exact versions from uv.lock + CuPy for the GPU
```

`--extra gpu` installs CuPy, which is only needed on the cluster (it is defined once in `pyproject.toml` with
`uv add --optional gpu cupy-cuda12x`). Without CuPy everything still works, but runs on the cpu.

Later updates of the code: `git pull` (and `uv sync --extra gpu` if dependencies changed).

### 6.2 Once: data in the workspace

Copy the videos from your own computer:

```bash
# on the cluster, once: create a workspace (prints its path; check with ws_list, extend with ws_extend)
ws_allocate whiskertracking 90
mkdir -p /lustre/scratch/data/<user>-whiskertracking/videos
scp *.mp4 <user>@marvin.hpc.uni-bonn.de:/lustre/scratch/data/<user>-whiskertracking/videos/
```

Then enter these folders in `config/paths_cluster.py`:

```python
class PATHS:
    INPUT = "/lustre/scratch/data/<user>-whiskertracking/videos"
    OUTPUT = "/lustre/scratch/data/<user>-whiskertracking/output"
```

Copy the results you need back to your own computer.

### 6.3 Check before submitting

```bash
cd ~/whiskertracking
source .venv/bin/activate
python run_cluster.py --count                 # number of videos found -> must not be 0
```

The videos are numbered 0 … N-1 in alphabetical order (array task 3 processes the 4th video).

Look at the `#SBATCH` lines at the top of `submit_cluster.sh`:

| Line | Meaning |
|---|---|
| `--partition=mlgpu_short` | Marvin A40 GPU nodes. `mlgpu_devel` (1 h) for tests, `mlgpu_medium` (1 d), `mlgpu_long` (7 d), `sgpu_*` (A100). On Bender: `A40devel`, `A40short`, `A40medium`, `A100*`. |
| `--time=08:00:00` | Maximum run time of **one** video; must fit the time limit of the partition (`sinfo`). |
| `--gres=gpu:1` | One GPU per job. For a CPU partition (e.g. `intelsr_short`) delete this line. |
| `--cpus-per-task=8`, `--mem=32G` | CPU cores and memory per job. |
| `--account=...` | Marvin only, if you have no default account (`sacctmgr modify user set defaultaccount=<NAME> where name=<YOU>`). |

### 6.4 Submit

```bash
cd ~/whiskertracking
source .venv/bin/activate
mkdir -p logs                                 # SLURM does not create the log folder itself
N=$(python run_cluster.py --count)
sbatch --array=0-$((N - 1)) submit_cluster.sh
```

- `sbatch` options (`--array`, `--partition`, `--time`, …) go **before** the script name and override the
  `#SBATCH` lines.
- Arguments **after** the script name are passed on to `run_cluster.py`, e.g. only wall tracking and reach:
  `sbatch --array=0-$((N - 1)) submit_cluster.sh --analysis wall reach`
- Test with one video first: `sbatch --array=0 --partition=mlgpu_devel --time=01:00:00 submit_cluster.sh`
- If the array is larger than the number of videos, the extra tasks simply exit. The highest index must be
  below the cluster's `MaxArraySize` (`scontrol show config | grep -i maxarray`).

### 6.5 Follow the jobs and check the results

```bash
squeue -u $USER                               # waiting (PD) and running (R) jobs
scancel <jobid>                               # cancel all tasks of an array
scancel <jobid>_3                             # cancel only task 3
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS   # status, run time and memory afterwards
cat logs/<jobid>_3.out                        # output of task 3 (errors: logs/<jobid>_3.err)
```

Every log shows which node and gpu was used, and the line `wall backend: CUDA (...)` or `CPU (OpenCV)` tells
whether the gpu was really used. The results are in `OUTPUT/<video>/whisker|wall|reach/`, as locally.

Copy the results to your own computer (run this **on your own computer**):

```bash
scp -r <user>@marvin.hpc.uni-bonn.de:/lustre/scratch/data/<user>-whiskertracking/output ./data/
```

### 6.6 Notes

- **Overlay videos** are switched off in `paths_cluster.py` (`WHISKER_VIDEO`, `WALL_VIDEO`), because they take a
  lot of time and space. If switched on, they are written with the gpu encoder (NVENC) when the `ffmpeg` module
  is available.
- **Already finished videos:** with `OVERWRITE = False` in `params.py`, resubmitting skips everything that
  already exists. Only failed or missing videos are then computed again.
- **Comparing parameter sets:** the output folders do not contain the parameter values, so a second run
  overwrites the first. For a second parameter set, copy `config/params.py` and `config/paths_cluster.py`
  (with a different `OUTPUT` folder) and pass both:
  `sbatch --array=0-$((N - 1)) submit_cluster.sh --params config/params_test.py --paths config/paths_cluster_test.py`


### 6.7 Options of `run_cluster.py`

| Option | Meaning |
|---|---|
| `--index i` | process video number `i` (default: `SLURM_ARRAY_TASK_ID`) |
| `--count` | only print the number of videos in `PATHS.INPUT` |
| `--analysis whisker wall reach` | run only the selected analysis (default: `ANALYSIS` in `params.py`) |
| `--paths`, `--params` | other config files (default: `config/paths_cluster.py`, `config/params.py`) |


