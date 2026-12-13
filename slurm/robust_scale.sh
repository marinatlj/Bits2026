#!/bin/bash
# Robust scale-rule validation (10 tasks, 1 GPU each):
#  0-5  synthetic children v2 (public data): {inphase/T1-like, inphase+infiltration, water+infiltration} x {HV015, P001}
#  6-9  real cases (aggregates only): rule argmax, plateau 0.95, 0.90, 0.85
#SBATCH --job-name=md_robust
#SBATCH --account=nct_404
#SBATCH --qos=acc_training
#SBATCH --array=0-9
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=logs/robust_%A_%a.out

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

ZIPS=(public/MuscleDecode-HV015_1.zip public/MuscleDecode-MyoSegmenTUM-P001_1.zip)
CONTRAST=(inphase inphase water)
INFIL=(0.0 0.5 0.5)
RULES=("argmax 0.85" "plateau 0.95" "plateau 0.90" "plateau 0.85")
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -lt 6 ]; then
  c=$((i / 2)); z=$((i % 2))
  python tools/scale_study.py synth "${ZIPS[$z]}" --factors 1.0,0.65,0.5,0.4 \
      --contrast "${CONTRAST[$c]}" --infiltration "${INFIL[$c]}" > "results_scale/v2_synth_${i}.jsonl"
else
  set -- ${RULES[$((i - 6))]}
  python tools/compare_scale_rules.py "$CASES" --rule "$1" --p "$2" > "results_scale/v2_cases_${1}_${2}.jsonl"
fi
