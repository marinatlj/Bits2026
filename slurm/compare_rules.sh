#!/bin/bash
# Old vs new scale rule on the real cases (aggregates only) and on synthetic children (public data).
#   MODE=cases sbatch slurm/compare_rules.sh
#   MODE=synth sbatch slurm/compare_rules.sh
#SBATCH --job-name=md_rules
#SBATCH --account=nct_404
#SBATCH --qos=acc_training
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=logs/rules_%x_%j.out

set -euo pipefail
PROJECT=${PROJECT:-$HOME/Bits2026}
CASES=${CASES:-"$HOME/muscle-decode/Muscle Decode/Muscle Decode/casos"}
MODE=${MODE:-cases}
cd "$PROJECT"
mkdir -p results_scale
module purge
module load intel mkl python/3.12.1
unset PYTHONPATH
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
export TOTALSEG_HOME_DIR="$PROJECT/models/totalseg"
export TMPDIR=/dev/shm/md_${SLURM_JOB_ID}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export nnUNet_raw=$TMPDIR nnUNet_preprocessed=$TMPDIR nnUNet_results=$TMPDIR
if [ "$MODE" = cases ]; then
  python tools/compare_scale_rules.py "$CASES" > results_scale/compare_rules_cases.jsonl
else
  python tools/synthetic_children.py eval public/MuscleDecode-HV015_1.zip public/MuscleDecode-MyoSegmenTUM-P001_1.zip \
      --factors 1.0,0.8,0.65,0.5,0.4,0.35 > results_scale/synth_newrule.txt
fi
