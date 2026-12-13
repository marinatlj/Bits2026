# MareNostrum: preparación offline y validación dejando un caso fuera (LOCO)

## 1. Preparar en una máquina con internet (Linux x86_64, o Windows bajando wheels de Linux)
```bash
mkdir -p wheelhouse
# torch + CUDA (wheels Linux, Python 3.11)
pip download torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121 \
    --platform manylinux2014_x86_64 --python-version 3.11 --only-binary=:all: -d wheelhouse
pip download -r requirements.txt --platform manylinux2014_x86_64 --python-version 3.11 \
    --only-binary=:all: -d wheelhouse
```
Si algún paquete no tiene wheel binaria (`--only-binary` falla), descargarlo sin esa opción en una máquina Linux.

Copiar al cluster el repo, `third_party/MuscleMap` (con `scripts/models/wholebody/v1.4/`, los pesos) y `models/totalseg/`:
```bash
rsync -av --exclude .venv --exclude "Muscle Decode" ./ USER@transfer1.bsc.es:Bits2026/
rsync -av wheelhouse USER@transfer1.bsc.es:Bits2026/
```
Los casos **no** se copian desde el portátil: se usa la carpeta de solo lectura que den los organizadores en el entorno aprobado.

## 2. Instalar en el cluster (sin internet)
```bash
cd ~/Bits2026
module load python/3.11   # o el módulo equivalente disponible
python -m venv .venv && source .venv/bin/activate
pip install --no-index --find-links wheelhouse torch==2.4.1 torchvision==0.19.1
pip install --no-index --find-links wheelhouse -r requirements.txt
pip install --no-index --no-deps -e third_party/MuscleMap
python -c "import torch; print(torch.cuda.is_available())"   # en un nodo con GPU
```
MuscleMap no tiene conexión con Zenodo y usa automáticamente la copia local de los pesos (v1.4).

## 3. Prueba rápida y lanzamiento
```bash
# prueba rápida (1 GPU, ~10 min): 2 series de entrenamiento, 1 época
srun --account=TODO --qos=acc_debug --gres=gpu:1 --cpus-per-task=20 -t 00:30:00 \
     bash -c 'source .venv/bin/activate; TMPDIR=/dev/shm python experimentos/lora/loco.py --cases $CASES --fold-case sma --quick'
# malla completa: 10 casos × 4 configuraciones = 40 GPUs
sbatch slurm/loco_array.sh
# resumen
python experimentos/lora/loco_report.py results
```

## 4. Configuraciones (`loco.py`, CONFIGS)
| id | nombre | rank | épocas | aumento de grasa |
|---|---|---|---|---|
| 0 | r8_e10_fat | 8 | 10 | sí |
| 1 | r8_e10_nofat | 8 | 10 | no (ablación: ¿ayuda el aumento de grasa?) |
| 2 | r16_e20_fat | 16 | 20 | sí |
| 3 | r4_e5_fat | 4 | 5 | sí |

`task_id = config × 10 + fold`: con `--array=0-9` solo se lanza la configuración 0.

## 5. Cómo leer los resultados
- **Métrica independiente**: el Dice frente a TotalSegmentator, que nunca se usa para entrenar. Si LoRA lo sube en la mayoría de casos dejados fuera, el adaptador aporta.
- **Identificados / esperados no detectados**: útiles, pero dependen de umbrales heurísticos.
- **Confianza y acuerdo**: con autoentrenamiento suelen subir solos. **No sirven por sí mismos para demostrar mejora.**
- `voxels_changed_frac`: cuánto cambia el adaptador respecto al modelo base. Si es casi 0, no hace nada; si es grande y el Dice baja, está estropeando.

## 6. Normas de datos
- El adaptador **solo existe en memoria** durante cada tarea de `loco.py` y no se guarda nunca.
- `TMPDIR` apunta a `/dev/shm` y se borra al terminar la tarea.
- Logs y `results/` contienen solo métricas agregadas y nombres de serie anonimizados: **nada de imágenes ni máscaras**.
- Para la demo con adaptador hay que entrenarlo con `experimentos/lora/train_adapter.py --out /dev/shm/...` y borrarlo después del hackathon.
