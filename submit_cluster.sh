#!/bin/bash
#SBATCH --job-name=whiskertracking
#SBATCH --output=logs/%A_%a.out          # %A = array job ID, %a = array task ID (= video index)
#SBATCH --error=logs/%A_%a.err
#SBATCH --ntasks=1                       # one process per array task
#SBATCH --cpus-per-task=8                # CPU cores per task (video decoding, whisker tracking, ffmpeg)
#SBATCH --mem=32G                        # memory per task
#SBATCH --time=08:00:00                  # must fit the time limit of the partition
#SBATCH --partition=mlgpu_short          # Marvin A40 GPU nodes; alternatives: mlgpu_devel (1 h, for tests),
                                         # mlgpu_medium (1 d), mlgpu_long (7 d), sgpu_* (A100);
                                         # on Bender: A40devel / A40short / A40medium / A100*
#SBATCH --gres=gpu:1                     # one GPU per task (gpu:a40:1 to be explicit; remove for a CPU partition, e.g. intelsr_short)
#SBATCH --array=0-99                     # default; better give the exact range when submitting:
                                         #   sbatch --array=0-<N-1> submit_cluster.sh
##SBATCH --account=mygroup               # Marvin only, if you have no default account

# One array task = one video (index in the sorted input folder of config/paths_cluster.py).
# Submit from the project folder (logs/ must exist):
#   mkdir -p logs
#   sbatch --array=0-$(( $(python run_cluster.py --count) - 1 )) submit_cluster.sh
# Arguments after the script name are passed on to run_cluster.py, e.g.:
#   sbatch --array=0-9 submit_cluster.sh --analysis wall reach

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"         # project folder (where sbatch was called)

# environment
set +u                                   # module scripts use unset variables
module load CUDA 2>/dev/null || echo "No CUDA module -> wall tracking runs on the CPU"
module load ffmpeg 2>/dev/null || echo "No ffmpeg module -> overlay videos use the OpenCV writer"
source .venv/bin/activate                # created once with: uv sync --extra gpu
set -u

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

# does this task have a video?
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
TASK_MAX="${SLURM_ARRAY_TASK_MAX:-$TASK_ID}"
N=$(python run_cluster.py "$@" --count)  # "$@": counts in the same input folder if --paths is given
if (( N == 0 )); then
    echo "No videos found: check PATHS.INPUT in the paths file" >&2
    exit 1
fi
if (( TASK_ID == 0 && N > TASK_MAX + 1 )); then
    echo "WARNING: ${N} videos, but the array only goes to ${TASK_MAX}: videos $(( TASK_MAX + 1 )) to $(( N - 1 )) are not processed." >&2
    echo "Submit with: sbatch --array=0-$(( N - 1 )) submit_cluster.sh" >&2
fi
fi
if (( TASK_ID >= N )); then
    echo "Task ${TASK_ID}: no video (only ${N} videos). Exiting."
    exit 0
fi

# Slurm sets CUDA_VISIBLE_DEVICES for --gres=gpu; fallback so tasks on one node do not share a gpu
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${SLURM_LOCALID:-0}"
fi

echo "Node $(hostname), task ${TASK_ID} of ${N}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-none}"
python run_cluster.py --index "$TASK_ID" "$@"
echo "Task ${TASK_ID} finished."