# MuscleDecode — prototipo (identificar músculos y delimitar contornos)

**Entrada**: una serie DICOM axial T1 (carpeta), leída en solo lectura.
**Salida**: para cada corte, la etiqueta y el contorno de cada músculo y su lado, la región anatómica del corte, una cuadrícula explicativa opcional y una tabla de hallazgos por músculo (estado ✅ identificado / ⚠️ dudoso / ⛔ no evaluable, con el motivo y los cortes que lo sustentan).

Todo se hace **en memoria**: no se guardan imágenes, máscaras ni informes. La única excepción es la verificación cruzada con TotalSegmentator, que usa un directorio temporal privado y lo borra al terminar; en el servidor conviene poner `TMPDIR=/dev/shm`.

## Cómo funciona
1. **Segmentación**: modelo de cuerpo entero de [MuscleMap](https://github.com/MuscleMap/MuscleMap) (UNet 2D, 113 etiquetas, código MIT) reimplementado sobre arrays.
2. **Adaptación al tamaño del niño**: el modelo se entrenó con adultos. A escala 1:1, el muslo de un niño de 5 años se confunde con una pantorrilla adulta, o directamente no se detecta. Por eso se prueba una serie de ampliaciones (1–3×) y se elige la que maximiza *cobertura del cuerpo × confianza*. La tabla de puntuaciones se muestra en el visor.
3. **Ensemble**: tres escalas alrededor de la mejor, más el espejo izquierda/derecha con intercambio de etiquetas. Se promedian las probabilidades y se calcula el **acuerdo** entre variantes en cada vóxel.
4. **Verificación cruzada** con TotalSegmentator `total_mr` (Apache-2.0) en las estructuras comunes: glúteos, iliopsoas, autóctonos, fémur y sacro.
5. **Reglas transparentes**:
   - región de cada corte según el área muscular por región, con rodilla cuando hay muslo y pierna a la vez;
   - músculos esperados no detectados;
   - coherencia de lateralidad y simetría izquierda/derecha;
   - recorte por el borde del campo de visión → "no evaluable".

   Los umbrales están en `muscledecode/analysis.py`.

## Uso
```powershell
.venv\Scripts\python app.py                 # visor en http://127.0.0.1:7860
.venv\Scripts\python run_case.py "Muscle Decode/casos" --details   # solo métricas agregadas
.venv\Scripts\python train_adapter.py --pseudo "Muscle Decode/casos" --epochs 3   # adaptador LoRA
```

## Instalación (de cero; en MareNostrum, preparar con internet y copiar)
```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
git clone --depth 1 https://github.com/MuscleMap/MuscleMap third_party/MuscleMap && pip install -e third_party/MuscleMap
pip install TotalSegmentator SimpleITK pydicom gradio numpy==1.24.4
python -c "from scripts.mm_util import ensure_model_downloaded as d; d('wholebody')"     # pesos MuscleMap v1.4
TOTALSEG_HOME_DIR=$PWD/models/totalseg totalseg_download_weights -t total_mr               # pesos TotalSegmentator MR
```
Después, copiar `third_party/` y `models/` al servidor, que no tiene conexión. MuscleMap usa su caché local si no hay internet.

## Adaptador LoRA (MareNostrum)
- `train_adapter.py` envuelve las convoluciones del UNet con adaptadores LoRA. La base queda congelada y la parte añadida empieza inicializada a cero.
- **Datos** (modo `--pseudo`): se entrena con **pseudoetiquetas** de alta confianza del propio ensemble, solo los vóxeles donde todas las variantes coinciden.
- **Aumentos**: incluyen **infiltración grasa simulada**.
- **Multi-GPU**: `torchrun --nproc_per_node=4 train_adapter.py ...`.

⚠️ Si se entrena con los casos, el adaptador **no se puede exportar**: se guarda en `$TMPDIR` y hay que borrarlo.

Sin referencia experta no se puede demostrar que mejore. Solo se puede medir si sube la concordancia y la cobertura frente al modelo base.

## Integrado del prototipo de Marc (rama `marc`)
- **Validación de la serie** (`io_dicom.validate_series`): exige RM, una sola serie, cortes axiales y geometría coherente; rechaza cortes duplicados; trata `MONOCHROME1`. Además **detecta saltos entre cortes**: el visor los avisa en el resumen y en el propio corte, y la z mostrada es la posición real.
- **Fantoma sintético** (`muscledecode/phantom.py`): muslos inventados generados en memoria, con referencia y un salto de 12 mm. Es la opción "★ Fantoma sintético" del visor, para demos públicas sin datos de pacientes. Su anatomía es muy simplificada, así que no sirve como medida de precisión.
- **Benchmark frente a referencia humana** (`tools/eval_myosegmentum.py`): Dice frente a las máscaras manuales de [MyoSegmenTUM](https://osf.io/svwa7/) (cuádriceps, isquiotibiales, grácil y sartorio, por lado). Lee los zips directamente. Resultado del modelo base: Dice ≈ 0,79 en 2 sujetos (0,83 en el paciente neuromuscular P001).

## Niños sintéticos: validación de la adaptación de escala frente a referencia manual
Los modelos y los datos etiquetados disponibles son de adultos. Por eso se transforman adultos de MyoSegmenTUM con segmentación manual en **"niños sintéticos"**:
- se reduce el tamaño de imagen y máscaras por un factor medido en nuestros casos (muslo de 0,37–0,70 veces el adulto);
- opcionalmente se usa contraste parecido a T1 (agua + grasa);
- opcionalmente se simula infiltración grasa.

El script es `tools/synthetic_children.py`, que se ejecuta en MareNostrum con `slurm/synthetic_children.sh`.

| Factor de tamaño | Escala fija 1:1 | Escala automática |
|---|---|---|
| 1,0 (adulto) | 0,79 | 0,79–0,80 |
| 0,5 | 0,44 | 0,74 |
| 0,4 (≈ ryr1/tpm3) | **0,01** | **0,76** |

Sin adaptación, el modelo falla por completo en niños pequeños.

**Regla de elección de escala** (`tools/scale_study.py`, `tools/scale_rules.py`, `tools/compare_scale_rules.py`, `tools/robust_report.py`):
- Una variante "meseta" (la mayor ampliación con ≥ p de la mejor puntuación) mejora en los sintéticos: 0,736 → 0,750 con p = 0,95.
- En los casos reales no mejora los indicadores anatómicos y con p ≤ 0,90 los empeora.
- **Por defecto se mantiene la regla de máxima puntuación** (`SCALE_RULE = "argmax"`). La meseta queda como opción.

**Limpieza anatómica** (`muscledecode/cleanup.py`, activada por defecto): en cada corte, cada músculo se queda con su pieza principal, y los trozos sueltos pasan al músculo que los rodea o se eliminan. La validación (`tools/validate_cleanup.py`) da:
- Dice frente a referencia manual sin cambios (0,7476 → 0,7476);
- fragmentación en los casos reales de 1,107 a 1,018, menor en las 20 series.

## Gradación de la infiltración grasa (Mercuri estimado en T1)
Módulo `muscledecode/grading.py`, basado en la rama de Marc (`marc-explainability`), simplificado y revalidado. No incluye la parte de informe.

**Qué mide.** Para cada músculo identificado con fiabilidad, el **% de su volumen interior con señal de grasa**, que es la definición de la escala de Mercuri: 0 normal, 1 < 30 %, 2 30–60 %, 3 > 60 %, 4 completo.

**Cómo decide qué es grasa.** T1 no tiene escala absoluta, así que cada corte se calibra con referencias de la propia imagen:
- **músculo sano**: el **percentil 10** de los vóxeles musculares fiables del corte (el tejido muscular sano que queda);
- **grasa**: el **percentil 80** de la grasa subcutánea (franja de 1,5–8 mm bajo la piel);
- un vóxel es graso si supera el **60 % del camino músculo→grasa**;
- el rango de grado se calcula moviendo ese punto al 50 % y al 70 %.

**Reglas adicionales:**
- Grado 0 hasta el 5 %: en un adulto sano medimos un 1,9 % de "volumen graso" de fondo.
- Solo se usa el interior del músculo, quitando 1 píxel de borde.
- Se descartan los cortes poco fiables.
- La serie solo se gradúa si **en la imagen** la grasa subcutánea es claramente más brillante que el músculo (cociente ≥ 1,3). El nombre de la secuencia solo genera un aviso.

**Validación** (`tools/grading_bench.py`). Se usa MyoSegmenTUM con imagen agua + grasa (parecida a T1) y el **PDFF Dixon** como referencia, en cuatro condiciones:
- adultos reales;
- infiltración sintética en parches (0–74 %);
- niños sintéticos (tamaño 0,5);
- infiltración difusa en todos los grupos.

| Referencia de músculo sano | Máscaras | Grado exacto | ±1 grado | Kappa ponderada | r |
|---|---|---|---|---|---|
| P35, corte 50 % (versión anterior) | manuales | 74 % (57 % en difusa) | 100 % | 0,90 | 0,980 |
| **P10, corte 60 % (actual)** | manuales | **86 %** (97 % en difusa) | 100 % | **0,95** | **0,994** |
| **P10, corte 60 % (actual)** | **nuestra segmentación** | 68 % | 98 % | 0,84 | 0,933 |

**Probado y descartado** (sin mejora medible):
- fracción grasa lineal por vóxel;
- mezcla de gaussianas;
- corrección N4;
- relleno de huecos;
- expansión del contorno por envoltura;
- expansión por probabilidad del modelo.

**Limitaciones:**
- En T1 los grados 0 y 1 se distinguen con poca seguridad (r ≈ 0,5 cuando el PDFF es menor del 20 %).
- Con infiltración difusa grave, la segmentación automática deja sin etiquetar parte del músculo graso, y la gradación puede **subestimar 5–15 puntos**.
- Los músculos con contorno dudoso se marcan como "no evaluable".

**Casos reales** (`tools/grading_cases.py`, solo métricas agregadas):
- todas las series son graduables;
- DMD, COL6, LAMA2 y TTN dan grados 1–3, y TK2, SMA y TPM3 casi todo grado 0;
- la concordancia izquierda/derecha está dentro de ±1 grado en el 86–100 % de los pares en casi todas las series;
- tarda menos de 1 s por serie.

Se han quitado la comparación con grados de experto y la máscara revisada (no tenemos referencia experta), así como la entrada de PDFF en el visor (los casos solo tienen T1).

## Validación dejando un caso fuera (MareNostrum)
`loco.py` entrena el adaptador con 9 casos y evalúa el modelo base y el modelo con LoRA en el 10.º. Se ejecutan 10 casos × 4 configuraciones como job array (`slurm/loco_array.sh`), y `loco_report.py` resume los resultados. Ver [slurm/README_marenostrum.md](slurm/README_marenostrum.md).

## Limitaciones conocidas
- Pies y tobillo no están en el modelo → se marcan como "sin músculos modelados".
- Los músculos con infiltración grasa intensa pueden no detectarse → aparecen como "esperado no detectado".
- Todos los umbrales son heurísticos y no hay referencia experta para calibrarlos.
