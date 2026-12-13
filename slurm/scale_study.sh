#!/bin/bash
# Scale-selection study: synthetic children (public data) + signals on the real cases (aggregates only).
#   MODE=synth sbatch slurm/scale_study.sh
#   MODE=cases sbatch slurm/scale_study.sh
#SBATCH --job-name=md_scale
#SBATCH --account=nct_404
#SBATCH --qos=acc_training
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=logs/scale_%x_%j.out

set -euo pipefail
PROJECT=${PROJECT:-$HOME/Bits2026}
CASES=${CASES:-"$HOME/muscle-decode/Muscle Decode/Muscle Decode/casos"}
MODE=${MODE:-synth}
cd "$PROJECT"
mkdir -p results_scale
module purge
module load intel mkl python/3.12.1
unset PYTHONPATH
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
export TMPDIR=/dev/shm/md_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
if [ "$MODE" = synth ]; then
  python tools/scale_study.py synth public/MuscleDecode-HV015_1.zip public/MuscleDecode-MyoSegmenTUM-P001_1.zip \
      --factors "${FACTORS:-1.0,0.8,0.65,0.5,0.4,0.35}" > results_scale/study_synth.jsonl
else
  python tools/scale_study.py cases "$CASES" > results_scale/study_cases.jsonl
fi
