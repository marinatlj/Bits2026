#!/bin/bash
# Synthetic-children benchmark on public MyoSegmenTUM data (no patient data involved).
#   FAT_KEEP=1.0 sbatch slurm/synthetic_children.sh      # size only
#   FAT_KEEP=0.5 sbatch slurm/synthetic_children.sh      # size + half subcutaneous fat
#SBATCH --job-name=md_synth
#SBATCH --account=nct_404
#SBATCH --qos=acc_debug
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:30:00
#SBATCH --output=logs/synth_%j.out

set -euo pipefail
PROJECT=${PROJECT:-$HOME/Bits2026}
FACTORS=${FACTORS:-1.0,0.8,0.65,0.5,0.4}
FAT_KEEP=${FAT_KEEP:-1.0}
cd "$PROJECT"
module purge
module load intel mkl python/3.12.1
unset PYTHONPATH
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
python tools/synthetic_children.py eval public/MuscleDecode-HV015_1.zip public/MuscleDecode-MyoSegmenTUM-P001_1.zip \
    --factors "$FACTORS" --fat-thin "$FAT_KEEP"
