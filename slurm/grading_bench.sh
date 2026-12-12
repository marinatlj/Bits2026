#!/bin/bash
# T1 fat-grading benchmark with our automatic segmentation (public MyoSegmenTUM data only).
#SBATCH --job-name=md_grade
#SBATCH --account=nct_404
#SBATCH --qos=acc_training
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:30:00
#SBATCH --output=logs/grade_%j.out
set -euo pipefail
cd "${PROJECT:-$HOME/Bits2026}"
mkdir -p results_grading
module purge; module load intel mkl python/3.12.1; unset PYTHONPATH; source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
python tools/grading_bench.py public/MuscleDecode-HV015_1.zip public/MuscleDecode-MyoSegmenTUM-P001_1.zip \
    --masks auto > results_grading/bench_auto.jsonl
