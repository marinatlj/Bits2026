#!/bin/bash
# Literature-pattern concordance of the fat grading on the real cases (aggregate numbers only).
#SBATCH --job-name=md_gpat
#SBATCH --account=nct_404
#SBATCH --qos=acc_training
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:00:00
#SBATCH --output=logs/gpat_%j.out
set -euo pipefail
cd "${PROJECT:-$HOME/Bits2026}"
CASES=${CASES:-"$HOME/muscle-decode/Muscle Decode/Muscle Decode/casos"}
mkdir -p results_grading
module purge; module load intel mkl python/3.12.1; unset PYTHONPATH; source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
python tools/grading_patterns.py "$CASES" > results_grading/patterns.txt
