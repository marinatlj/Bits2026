#!/bin/bash
# Reference-free checks of the fat grading on the real cases (aggregate numbers only).
#SBATCH --job-name=md_gcases
#SBATCH --account=nct_404
#SBATCH --qos=acc_training
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:00:00
#SBATCH --output=logs/gcases_%j.out
set -euo pipefail
cd "${PROJECT:-$HOME/Bits2026}"
CASES=${CASES:-"$HOME/muscle-decode/Muscle Decode/Muscle Decode/casos"}
mkdir -p results_grading
module purge; module load intel mkl python/3.12.1; unset PYTHONPATH; source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 TOTALSEG_HOME_DIR="$PWD/models/totalseg"
export TMPDIR=/dev/shm/md_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export nnUNet_raw=$TMPDIR nnUNet_preprocessed=$TMPDIR nnUNet_results=$TMPDIR
python tools/grading_cases.py "$CASES" > results_grading/cases.jsonl
