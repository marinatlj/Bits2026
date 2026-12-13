#!/bin/bash
# Clean-up validation: task 0 = public data with manual reference, task 1 = real cases (aggregates only)
#SBATCH --job-name=md_clean
#SBATCH --account=nct_404
#SBATCH --qos=acc_training
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:30:00
#SBATCH --output=logs/clean_%A_%a.out

set -euo pipefail
PROJECT=${PROJECT:-$HOME/Bits2026}
CASES=${CASES:-"$HOME/muscle-decode/Muscle Decode/Muscle Decode/casos"}
cd "$PROJECT"
mkdir -p results_scale
module purge
module load intel mkl python/3.12.1
unset PYTHONPATH
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
export TOTALSEG_HOME_DIR="$PROJECT/models/totalseg"
export TMPDIR=/dev/shm/md_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export nnUNet_raw=$TMPDIR nnUNet_preprocessed=$TMPDIR nnUNet_results=$TMPDIR
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  python tools/validate_cleanup.py public public/MuscleDecode-HV015_1.zip public/MuscleDecode-MyoSegmenTUM-P001_1.zip \
      > results_scale/cleanup_public.jsonl
else
  python tools/validate_cleanup.py cases "$CASES" > results_scale/cleanup_cases.jsonl
fi
