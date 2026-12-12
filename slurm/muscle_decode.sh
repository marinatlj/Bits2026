#!/usr/bin/env bash
set -euo pipefail

mode=${1:-development}
case "$mode" in
    development|evaluation) ;;
    *) printf 'Modo esperado: development o evaluation.\n' >&2; exit 2 ;;
esac
check=${2:-}
if [[ -n $check && ( $mode != development || $check != --gpu-check ) ]]; then
    printf 'La opción --gpu-check solo se admite con development.\n' >&2
    exit 2
fi

: "${MD_ACCOUNT:?Definid MD_ACCOUNT con la cuenta Slurm}"
: "${MD_PARTITION:?Definid MD_PARTITION con la partición GPU asignada}"
: "${MD_WEIGHTS:?Definid MD_WEIGHTS con la ruta absoluta de los pesos}"

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo"
gpu=${MD_GPU:-gpu:1}
time_limit=${MD_TIME:-00:30:00}
python=${MD_PYTHON:-python}
cpus=${MD_CPUS:-20}

x11=()
if [[ -z $check ]]; then
    : "${DISPLAY:?Abrid la sesión gráfica autorizada antes de lanzar el visor}"
    case "${MD_X11:-slurm}" in
        slurm) x11+=(--x11=first) ;;
        existing) ;; # DISPLAY already reaches the compute node through an approved session.
        *) printf 'MD_X11 debe ser slurm o existing.\n' >&2; exit 2 ;;
    esac
fi

queue=()
if [[ -n ${MD_QOS:-} ]]; then
    queue+=(--qos="$MD_QOS")
fi

args=(--mode "$mode" --weights "$MD_WEIGHTS")
if [[ -n $check ]]; then
    args+=("$check")
fi
if [[ $mode == development && -n ${MD_DEV_SERIES_DIR:-} ]]; then
    args+=(--development-series-dir "$MD_DEV_SERIES_DIR")
else
    : "${MD_CASES_ROOT:?Definid MD_CASES_ROOT con la ruta absoluta de casos}"
    args+=(--cases-root "$MD_CASES_ROOT")
fi
if [[ -n ${MD_CONFIG:-} ]]; then
    args+=(--config "$MD_CONFIG")
fi
if [[ $mode == evaluation ]]; then
    : "${MD_EXPERT_NPZ:?Definid MD_EXPERT_NPZ con la referencia experta autorizada}"
    args+=(--expert-npz "$MD_EXPERT_NPZ")
fi

ulimit -c 0
export CUDA_CACHE_DISABLE=1 CUDNN_LOGLEVEL_DBG=0 CUDNN_LOGDEST_DBG=
exec srun --nodes=1 --ntasks=1 --cpus-per-task="$cpus" \
    --account="$MD_ACCOUNT" --partition="$MD_PARTITION" --gres="$gpu" \
    --time="$time_limit" --job-name=muscle-decode --output=all --error=all --input=none \
    "${x11[@]}" "${queue[@]}" \
    "$python" -B -E -s -m muscle_decode "${args[@]}"
