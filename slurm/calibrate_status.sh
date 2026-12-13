#!/bin/bash
# Calibration of the identified/doubtful thresholds on public MyoSegmenTUM data (no patient data).
#SBATCH --job-name=md_calib
#SBATCH --account=nct_404
#SBATCH --qos=acc_training
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:30:00
#SBATCH --output=logs/calib_%j.out
set -euo pipefail
cd "${PROJECT:-$HOME/Bits2026}"
mkdir -p results_grading
module purge; module load intel mkl python/3.12.1; unset PYTHONPATH; source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
python tools/calibrate_status.py public/MuscleDecode-HV015_1.zip public/MuscleDecode-MyoSegmenTUM-P001_1.zip \
    --factors "${FACTORS:-1.0,0.8,0.65,0.5,0.4}" --contrasts water,inphase > results_grading/calib.jsonl
