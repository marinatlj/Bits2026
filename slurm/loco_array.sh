#!/bin/bash
# Leave-one-case-out grid on MareNostrum 5 (ACC, 4x H100 per node).
# 10 held-out cases x 4 LoRA configs = 40 tasks, 1 GPU each (= 10 nodes fully used).
#
#   sbatch slurm/loco_array.sh                  # full grid
#   sbatch --array=0-9 slurm/loco_array.sh      # only config 0 (10 folds)
#   then: python loco_report.py results
#
# EDIT the lines marked TODO (account / qos / paths) before submitting.
#SBATCH --job-name=md_loco
#SBATCH --account=TODO_ACCOUNT
#SBATCH --qos=TODO_QOS            # e.g. acc_debug for a first test, acc_<area> for the grid
#SBATCH --array=0-39%40
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=logs/loco_%A_%a.out   # logs contain only aggregate metrics

set -euo pipefail
PROJECT=${PROJECT:-$HOME/Bits2026}           # TODO: repo checkout on the cluster
CASES=${CASES:-/path/to/read-only/casos}     # TODO: organiser-controlled read-only case folder

cd "$PROJECT"
mkdir -p logs results
# module load ...                            # TODO if your venv needs a specific Python/CUDA module
source .venv/bin/activate

# No persistent temporary files: everything temporary goes to RAM and is removed at the end.
export TMPDIR=/dev/shm/md_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export TOTALSEG_HOME_DIR="$PROJECT/models/totalseg"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

python loco.py --cases "$CASES" --task-id "$SLURM_ARRAY_TASK_ID" --results results
