#!/bin/bash
# Leave-one-case-out grid on MareNostrum 5 (ACC, 4x H100 per node).
# N held-out cases x 4 LoRA configs, 1 GPU per task. 9 cases with images (sepn1 is empty): --array=0-35.
# acc_training allows 320 cores per user -> at most 16 tasks of 20 cores at once (%16).
#
#   sbatch slurm/loco_array.sh                  # full grid (9 cases x 4 configs)
#   sbatch --array=0-8 slurm/loco_array.sh     # only config 0
#   then: python experimentos/lora/loco_report.py results
#
# Override with env vars: MD_ACCOUNT, MD_QOS, PROJECT, CASES.
#SBATCH --job-name=md_loco
#SBATCH --account=nct_404
#SBATCH --qos=acc_training
#SBATCH --array=0-35%16
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=logs/loco_%A_%a.out   # logs contain only aggregate metrics

set -euo pipefail
PROJECT=${PROJECT:-$HOME/Bits2026}
CASES=${CASES:-"$HOME/muscle-decode/Muscle Decode/Muscle Decode/casos"}   # read-only use

cd "$PROJECT"
mkdir -p logs results
module purge
module load intel mkl python/3.12.1   # python/3.12.1 on ACC needs intel + mkl
unset PYTHONPATH                       # the module sets it; keep the venv isolated
source .venv/bin/activate

# No persistent temporary files: everything temporary goes to RAM and is removed at the end.
export TMPDIR=/dev/shm/md_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export TOTALSEG_HOME_DIR="$PROJECT/models/totalseg"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export nnUNet_raw=$TMPDIR nnUNet_preprocessed=$TMPDIR nnUNet_results=$TMPDIR
export CUDA_CACHE_DISABLE=1

python experimentos/lora/loco.py --cases "$CASES" --task-id "$SLURM_ARRAY_TASK_ID" --results results
