# Whisker & wall tracking

```
config/      paths_local.py, paths_cluster.py (per computer: paths, CPU/GPU, which files are written)
             params.py (shared parameters)
data/        raw/ (originals), input/ (videos to process), output/<video>/{whisker,wall,reach}/
src/         config.py, io.py, whisker.py, wall.py, reach.py, pipeline.py
run_local.py     all videos one after another on this computer
run_cluster.py   one video per job; submit_cluster.sh submits all as a SLURM job array
```

whisker and wall are independent analyses of the video; reach combines their CSVs.

Setup: `pip install -r requirements.txt` (GPU for the wall tracking: `pip install cupy-cuda12x`).

```
python run_local.py                              # all videos in the input folder
python run_local.py --video data/input/X.mp4     # one video
python run_local.py --analyses wall reach        # only these analyses
bash submit_cluster.sh                           # cluster: one job per video
```

Which files are written: class OUTPUTS in config/paths_local.py / paths_cluster.py (one switch per file).