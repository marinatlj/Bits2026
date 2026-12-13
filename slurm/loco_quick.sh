#!/bin/bash
# Quick check (~15-30 min, 1 GPU): one held-out case, 2 training series, 1 epoch.
#   sbatch slurm/loco_quick.sh            # default fold: tpm3
#   FOLD=sma sbatch slurm/loco_quick.sh
#SBATCH --job-name=md_quick
#SBATCH --account=nct_404
#SBATCH --qos=acc_debug
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=00:45:00
#SBATCH --output=logs/quick_%j.out

set -euo pipefail
PROJECT=${PROJECT:-$HOME/Bits2026}
CASES=${CASES:-"$HOME/muscle-decode/Muscle Decode/Muscle Decode/casos"}
FOLD=${FOLD:-tpm3}
cd "$PROJECT"
mkdir -p logs results_quick
module purge
module load intel mkl python/3.12.1
unset PYTHONPATH
source .venv/bin/activate
export TMPDIR=/dev/shm/md_${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export TOTALSEG_HOME_DIR="$PROJECT/models/totalseg"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUDA_CACHE_DISABLE=1
export nnUNet_raw=$TMPDIR nnUNet_preprocessed=$TMPDIR nnUNet_results=$TMPDIR
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python experimentos/lora/loco.py --cases "$CASES" --fold-case "$FOLD" --quick --results results_quick
