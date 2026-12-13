# MuscleDecode — prototipo (identificar músculos y delimitar contornos)

## Instalación completa para analizar RM en local

Selecciona `marc-explainability` y usa Python **3.11 de 64 bits**.
En Windows guarda el proyecto en una ruta corta fuera de OneDrive, por ejemplo
`C:\Git\Bits2026`. La primera instalación requiere internet y varios GB libres.

1. Abre **Instalar-local.cmd**. Crea el entorno `third_party/joel`, instala las
   dependencias y verifica MuscleMap v1.4 y TotalSegmentator MR rápido (852).
   No necesitas descargar manualmente los pesos ni clonar MuscleMap.
2. Una vez que termine, desconecta la red para trabajar con datos reales.
   Abre **Joel-local.cmd** y entra en [el visor](http://127.0.0.1:7870).
3. En **Carpeta de casos** escribe la ruta absoluta de la carpeta local autorizada,
   selecciona una serie y pulsa **Analizar**. La T1 debe ser axial y sin supresión grasa.
   El análisis funciona en CPU, aunque puede tardar varios minutos.
   Para comprobar la instalación sin pacientes elige **Fantoma sintético** y **Analizar**.

Los casos se obtienen por separado a través de los organizadores. No se descargan
ni se copian desde este repositorio. Usa un equipo y carpeta autorizados y fuera de
directorios sincronizados. Deja la verificación con TotalSegmentator desmarcada en
casos reales salvo que sus temporales estén en memoria y el entorno esté autorizado.
El instalador solo accede a dependencias, pesos públicos y una prueba sintética.

**Opciones de PowerShell**

```powershell
.\Instalar-local.cmd --device cpu
.\Instalar-local.cmd --device cuda
.\Instalar-local.cmd --check --smoke
```

Ejecuta solo la opción que necesites. Por defecto se elige CUDA 12.1 si se detecta
NVIDIA con `nvidia-smi`. Si el controlador no es compatible usa `--device cpu`.
`--check` comprueba la instalación sin descargar archivos y `--smoke` añade una
inferencia sintética con ambos modelos. Puedes repetir la instalación. Los pesos
verificados se reutilizan. Para fijar una ruta local sin modificar el código:

```powershell
$env:MD_CASES = 'D:\DatosLocales\casos'
.\Joel-local.cmd
```

**Linux o macOS** (instalador sin probar en estos sistemas)

```bash
python3.11 tools/install_local.py
export PYTHONPATH="$PWD/tools/offline" MD_HOST=127.0.0.1 MD_PORT=7870 MD_BATCH=1
export GRADIO_SHARE=False HF_HUB_OFFLINE=1 TOTALSEG_HOME_DIR="$PWD/models/totalseg"
third_party/joel/bin/python -B app.py
```

El instalador descarga los pesos públicos de [Zenodo](https://zenodo.org/records/21929873)
y [TotalSegmentator](https://github.com/wasserth/TotalSegmentator/releases/tag/v2.5.0-weights).
Verifica sus sumas SHA-256 antes de instalarlos en directorios excluidos de Git.
Los artículos, la validación Dixon de adultos y los adaptadores de entrenamiento
no son necesarios para la inferencia.

## Demo ligera sin pesos (alternativa)

Selecciona la rama `marc-explainability` y abre una terminal en la raíz.
Instala Python 3.11 de 64 bits. La primera instalación requiere conexión.
La demo utiliza datos inventados y funciona sin GPU, pesos ni casos.

**Windows · PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\Joel-local.cmd
```

**macOS o Linux**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-demo.txt
PYTHONPATH="$PWD/tools/offline" MD_HOST=127.0.0.1 MD_PORT=7870 GRADIO_SHARE=False HF_HUB_OFFLINE=1 .venv/bin/python -B app.py
```

Abre [el visor local](http://127.0.0.1:7870) y pulsa **Abrir ejemplo sintético**.
Despliega **Patrones publicados** para inspeccionar las comparaciones y los cortes.
El botón **Analizar** ejecuta inferencia y necesita la instalación completa de abajo.
La puntuación de patrones es experimental. No estima probabilidad de enfermedad.

Mantén los datos reales fuera de Git y de carpetas sincronizadas. Úsalos solo en
entornos autorizados. Para una presentación pública utiliza exclusivamente la demo.
El filtro de conexiones Python es una precaución adicional, no sustituye al aislamiento de red.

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

## Visor de explicabilidad en el equipo local

Con el entorno de este portátil ya instalado, ejecuta `Joel-local.cmd` y abre
`http://127.0.0.1:7870`. El lanzador utiliza `third_party/joel`, la configuración
incluida en `tools/offline/sitecustomize.py` y lotes de un corte. Si falta ese entorno usa `.venv`. Los pesos y entornos no se incluyen en Git.

- **Abrir ejemplo sintético** carga mediciones inventadas para probar los enlaces sin inferencia.
- **Fantoma sintético** en el selector y **Analizar** ejecuta los modelos sobre imágenes inventadas.
- En el informe, pulsa **Área máxima** y luego **Menor acuerdo** para comparar cortes.
  Los saltos de adquisición se indican aparte y se excluyen al comparar áreas contiguas.
  La falta de detección no permite inferir infiltración grasa.

Consulta [Patrones e infiltración](PATRONES.md) para interpretar el grado T1
exploratorio, las referencias Dixon y las comparaciones de señal por lado.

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
Módulo `muscledecode/grading.py`, basado en la rama de Marc (`marc-explainability`, solo la gradación, sin informe).

**Qué mide.** Para cada músculo, el **% de su volumen interior con señal de grasa**, que es la definición de Mercuri: 0 normal, 1 < 30 %, 2 30–60 %, 3 > 60 %, 4 completo. El grado 0 llega hasta el 5 % (en un adulto sano medimos un 1,9 % de fondo).

**Cómo decide qué es grasa.** En cada corte se calibra con la propia imagen:
- **músculo sano**: el **percentil 20** de los vóxeles musculares;
- **grasa**: el percentil 80 de la grasa subcutánea (franja de 1,5–8 mm bajo la piel);
- un vóxel es graso si supera la **mitad del camino** músculo→grasa;
- el rango de grado sale de mover ese punto al 40 % y al 60 %.

Además:
- Solo se usa el interior del músculo.
- Los músculos con contorno **dudoso** se gradúan con el aviso "grado orientativo"; los "no evaluables" no se gradúan.
- La serie solo se gradúa si es un **T1 espín-eco** y en la imagen la grasa es claramente más brillante que el músculo. Las series de **inversión-recuperación** (TIRM/STIR, etiqueta DICOM `ScanningSequence = IR`) no se gradúan: en imagen de magnitud el músculo parcialmente graso puede pasar por el nulo y verse oscuro, así que la intensidad no ordena los tejidos por su grasa. En nuestra serie DMD TIRM, la gradación contradecía la literatura (0,33, peor que el azar).

**Por qué esta configuración.** Es la única que queda arriba en los dos criterios de validación:

| Configuración | Casos reales: concordancia con la literatura¹ | Referencia PDFF, máscaras manuales² | Referencia PDFF, nuestra segmentación² | Infiltración difusa (manual / auto) |
|---|---|---|---|---|
| Marc (P35, 50 %, contorno completo) | 0,76 | — | 61 % · kappa 0,79 | — / 44 % |
| P10, 60 % | 0,68 (0,84 con dudosos) | 87 % · kappa 0,95 | 66 % · kappa 0,84 | 97 % / 54 % |
| **P20, 50 %, interior + dudosos (actual)** | **0,94** | 83 % · kappa 0,94 | **66 % · ±1 grado 98 % · kappa 0,84** | **97 % / 56 %** |

¹ `tools/grading_patterns.py`. Por cada par (músculo descrito como más afectado, músculo descrito como conservado) en los artículos de `Información/` (patrones extraídos por Marc en `muscledecode/patterns.json`, con fuente y página), cuenta si nuestro % de grasa es mayor en el primero. 0,5 = azar; 6 enfermedades con pares evaluables en T1 espín-eco (col6 0,67; lama2, lmna, ryr1, tpm3 y ttn 1,00), 32 pares. Corrección N4 y referencias locales (40 mm) no cambian la concordancia; las locales mejoran algo la simetría izquierda/derecha (mismo grado 0,76 → 0,80) y quedan como opción (`LOCAL_MM`), sin validar aún frente a PDFF.

² `tools/grading_bench.py`. MyoSegmenTUM con imagen agua + grasa (parecida a T1). La referencia es el % del volumen con PDFF ≥ 50 %, en adultos reales, infiltración sintética, niños sintéticos e infiltración difusa. La tabla da el grado exacto.

**Casos reales** (`tools/grading_cases.py`, agregados):
- se gradúa el 84 % de los músculos (726 de 868);
- izquierda y derecha coinciden dentro de ±1 grado en el 98 % de los pares;
- revisión en el visor: el ámbar cae siempre dentro del músculo (0 píxeles en grasa subcutánea o hueso, 272 músculos), su número coincide con el % de la tabla, y los músculos descritos como afectados tienen más ámbar que los conservados;
- tarda menos de 1 s por serie.

**Probado y descartado:** fracción grasa lineal, mezcla de gaussianas, corrección N4, relleno de huecos, expansión del contorno (por envoltura y por probabilidad del modelo).

**Limitaciones:**
- En T1, los grados 0 y 1 se distinguen con poca seguridad (se muestra el rango).
- Con infiltración difusa grave, la segmentación automática pierde parte del músculo graso y la gradación puede **subestimar**.
- Los grados de los músculos dudosos son orientativos.

En esta rama, **Señal T1** resalta en amarillo los píxeles contados por la gradación.
El informe enlaza los cortes representativos e influyentes y separa los grados orientativos de los contrastes automáticos.
La comprobación de Dixon se ejecuta por separado. El visor no requiere máscaras ni grados de experto.
La concordancia por parejas de la tabla anterior evalúa el patrón conocido. La priorización del informe compara todas las fichas sobre cortes compartidos y puede abstenerse. Ambas pruebas reutilizan casos de desarrollo.

## Validación dejando un caso fuera (MareNostrum)
`loco.py` entrena el adaptador con 9 casos y evalúa el modelo base y el modelo con LoRA en el 10.º. Se ejecutan 10 casos × 4 configuraciones como job array (`slurm/loco_array.sh`), y `loco_report.py` resume los resultados. Ver [slurm/README_marenostrum.md](slurm/README_marenostrum.md).

## Limitaciones conocidas
- Pies y tobillo no están en el modelo → se marcan como "sin músculos modelados".
- Los músculos con infiltración grasa intensa pueden no detectarse → aparecen como "esperado no detectado".
- Todos los umbrales son heurísticos y no hay referencia experta para calibrarlos.
