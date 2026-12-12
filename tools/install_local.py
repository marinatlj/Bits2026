"""Install the local viewer. Only fixed public model URLs are used."""
from pathlib import Path
import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "third_party/joel"
PY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MM = ROOT / "third_party/MuscleMap/scripts/models/wholebody/v1.4"
TS = ROOT / "models/totalseg"
DATASET = "Dataset852_TotalSegMRI_total_3mm_1088subj"
TRAINER = "nnUNetTrainer_2000epochs_NoMirroring__nnUNetPlans__3d_fullres"
WEIGHTS = TS / "nnunet/results" / DATASET / TRAINER
MM_FILES = {
    "contrast_agnostic_wholebody_model.json": "82c74f854ab74d8770e6e2b9a240bd23ccc646a7b71b13e6cfd8f9919d2acb26",
    "contrast_agnostic_wholebody_model.pth": "45dfa2843d2e0b1fd842152d6a79bfd4bcb90899c076ceb6346c59da9a79a16c",
}
TS_FILES = {
    "dataset.json": "bffca65d47dba5c992162f1d2d06cb6f6f3e1b5b433162c034f5d5c834fc9e05",
    "plans.json": "7aecce88df8c6d25164a7c9995868cc82bbee03942e9be165f6a658def9984c1",
    "dataset_fingerprint.json": "caa0a0fed7cf2c55a49b00ef4ec2a9040bf10e15e30e04e832d305f23af67c7e",
    "fold_0/checkpoint_final.pth": "8357596afa397d8ac128cf7121b5cc882a140f47d6b7d8740b01a9d18c037d8d",
}
ZIP_SHA = "6d0d0691e5b09c9faf3a70198ce0d0ccbb8ee1271a72af8f9452565c8df6461b"


def matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def write_verified(stream, dest, digest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            shutil.copyfileobj(stream, out, length=1024*1024)
            out.close()
            if not matches(tmp, digest):
                raise ValueError(f"SHA-256 incorrecto para {dest.name}")
            tmp.replace(dest)
        finally:
            out.close()
            tmp.unlink(missing_ok=True)


def download(url, dest, digest):
    if matches(dest, digest):
        return
    print("Descargando", dest.name, flush=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                write_verified(response, dest, digest)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def models(check=False):
    for name, digest in MM_FILES.items():
        if check:
            if not matches(MM/name, digest):
                raise ValueError(f"Falta o no coincide {name}")
        else:
            download(f"https://zenodo.org/api/records/21929873/files/{name}/content", MM/name, digest)
    if all(matches(WEIGHTS/name, digest) for name, digest in TS_FILES.items()):
        return
    if check:
        raise ValueError("Faltan pesos de TotalSegmentator o no coinciden")
    archive = ROOT / "models" / (DATASET+".zip")
    download("https://github.com/wasserth/TotalSegmentator/releases/download/"
             f"v2.5.0-weights/{DATASET}.zip", archive, ZIP_SHA)
    with zipfile.ZipFile(archive) as z:
        for name, digest in TS_FILES.items():
            with z.open(f"{DATASET}/{TRAINER}/{name}") as src:
                write_verified(src, WEIGHTS/name, digest)


def install(device):
    if not PY.exists():
        if ENV.exists():
            raise RuntimeError(f"Entorno incompleto en {ENV}. Revísalo antes de continuar.")
        ENV.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "venv", str(ENV)], check=True)
    subprocess.run([str(PY), "-c", "import sys; sys.exit(sys.version_info[:2] != (3,11))"], check=True)
    pip = [str(PY), "-m", "pip", "--disable-pip-version-check", "install", "--timeout", "600"]
    subprocess.run([str(PY), "-m", "ensurepip", "--upgrade"], check=True)
    subprocess.run(pip + ["--upgrade", "pip", "setuptools<81", "wheel"], check=True)
    gpu = device == "cuda" or (device == "auto" and shutil.which("nvidia-smi") and
        subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.DEVNULL).returncode == 0)
    index = "cu121" if gpu else "cpu"
    print("PyTorch", index, flush=True)
    if sys.platform == "darwin":
        torch = ["torch==2.4.1", "torchvision==0.19.1"]
    else:
        torch = [f"torch==2.4.1+{index}", f"torchvision==0.19.1+{index}",
                 "--index-url", f"https://download.pytorch.org/whl/{index}"]
    subprocess.run(pip + torch, check=True)
    subprocess.run(pip + ["-r", str(ROOT/"requirements.txt"), "setuptools<81"], check=True)
    subprocess.run([str(PY), "-m", "pip", "check"], check=True)


def verify(smoke):
    from totalsegmentator.config import setup_totalseg, set_config_key, get_config
    setup_totalseg()
    set_config_key("send_usage_stats", False)
    set_config_key("statistics_disclaimer_shown", True)
    if get_config()["send_usage_stats"]:
        raise RuntimeError("No se pudo desactivar la telemetría")
    from muscledecode.segment import MuscleMapSegmenter
    from muscledecode.example import example
    from muscledecode.pipeline import analyse_volume
    import app
    model = MuscleMapSegmenter(model_dir=MM)
    print("MuscleMap", model.version, model.device, flush=True)
    app.run_example()
    if smoke:
        vol = example()["volume"]
        result = analyse_volume(vol, model, use_totalseg=True)
        if result["totalseg"] is None:
            raise RuntimeError("Falló la prueba de TotalSegmentator")
        print("Prueba sintética con ambos modelos correcta")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    parser.add_argument("--check", action="store_true", help="Verificar sin instalar ni descargar")
    parser.add_argument("--smoke", action="store_true", help="Ejecutar los dos modelos con datos sintéticos")
    args = parser.parse_args()
    os.chdir(ROOT)
    if sys.version_info[:2] != (3,11) or platform.architecture()[0] != "64bit":
        raise RuntimeError("Usa Python 3.11 de 64 bits")
    if not args.check:
        install(args.device)
    models(args.check)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT/"tools/offline"), str(ROOT)]),
               TOTALSEG_HOME_DIR=str(TS), TOTALSEG_WEIGHTS_PATH=str(TS/"nnunet/results"),
               GRADIO_ANALYTICS_ENABLED="False", HF_HUB_OFFLINE="1", MD_BATCH="1",
               MD_CASES=str(ROOT/"tools/offline"), PYTHONUTF8="1")
    subprocess.run([str(PY), "-B", str(Path(__file__).resolve()), "_verify"] +
                   (["--smoke"] if args.smoke else []), env=env, check=True)
    print("Instalación verificada. En Windows abre Joel-local.cmd.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_verify"]:
        verify("--smoke" in sys.argv)
    else:
        main()
