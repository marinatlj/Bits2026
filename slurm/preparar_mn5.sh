#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
bundle=${MD_BUNDLE_DIR:-"$repo/mn5-deps"}
torch='torch==2.6.0+cu124'
model='contrast_agnostic_wholebody_model'
record='https://zenodo.org/records/19976940/files'

case "${1:-}" in
    descargar)
        python=${MD_DOWNLOAD_PYTHON:-python3}
        "$python" -c 'import platform, sys; sys.exit(0 if sys.platform == "linux" and platform.machine() == "x86_64" and sys.version_info[:2] == (3, 12) else "Se necesita Python 3.12 en Linux x86_64.")'
        mkdir -p -- "$bundle/wheels" "$bundle/modelo"
        "$python" - "$bundle" <<'PY'
import shutil
import sys

if shutil.disk_usage(sys.argv[1]).free < 3 * 1024**3:
    sys.exit("El paquete CUDA necesita varios GiB libres. Indicad otra carpeta con MD_BUNDLE_DIR.")
PY
        "$python" -m pip download --no-cache-dir --only-binary=:all: --dest "$bundle/wheels" \
            --index-url https://download.pytorch.org/whl/cu124 "$torch"
        "$python" -m pip download --no-cache-dir --only-binary=:all: --dest "$bundle/wheels" \
            --find-links "$bundle/wheels" -r "$repo/requirements.txt" "$torch"
        for extension in json pth; do
            file="$bundle/modelo/$model.$extension"
            curl -fL --retry 2 -o "$file.part" "$record/$model.$extension?download=1"
            mv -- "$file.part" "$file"
        done
        printf 'Paquete listo en %s\n' "$bundle"
        ;;
    instalar)
        python -E -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Cargad el módulo Python 3.12 de MareNostrum.")'
        if [[ ! -s "$bundle/modelo/$model.json" || ! -s "$bundle/modelo/$model.pth" ]]; then
            printf 'Faltan los archivos del modelo en %s/modelo.\n' "$bundle" >&2
            exit 1
        fi
        python -E -m venv "$repo/.venv-mn5"
        python="$repo/.venv-mn5/bin/python"
        "$python" -E -m pip install --no-cache-dir --no-index --find-links "$bundle/wheels" \
            -r "$repo/requirements.txt" "$torch"
        "$python" -E -m pip check
        "$python" -B -E -s -c 'import tkinter, numpy, pydicom, PIL, torch, monai, nibabel; assert torch.version.cuda is not None, "Falta PyTorch con CUDA"; print("Entorno listo. CUDA de PyTorch:", torch.version.cuda)'
        ;;
    *)
        printf 'Uso: bash slurm/preparar_mn5.sh descargar|instalar\n' >&2
        exit 2
        ;;
esac
