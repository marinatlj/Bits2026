# Muscle Decode

El visor lee una serie de RM DICOM y permite elegir un corte axial de medio muslo. Sobre la imagen propone los contornos del recto femoral, el vasto lateral y el grácil de ambos lados. Cada contorno se puede ocultar para revisar el borde. La graduación de grasa y el diagnóstico quedan para otra fase.

| Uso | Carpeta relativa a `casos` |
|---|---|
| Desarrollo | `tk2/MR TRAT1 TSE muslo` |
| Evaluación reservada | `tpm3/MR t1_tse_TRA_448-2` |

El modo de desarrollo abre exclusivamente la primera carpeta. El caso completo `tpm3` queda reservado desde el inicio. La carpeta axial de la tabla es la candidata para obtener la referencia experta. Antes de anotar, confirmad con la organización que corresponde a un paciente distinto y que contiene el corte de medio muslo elegido. Fijad el corte, los pesos y el protocolo de revisión antes de ver propuestas en este caso.

## Primera prueba real en MareNostrum

1. Usad una sesión gráfica del entorno autorizado por la organización. El visor necesita Tcl/Tk y un `DISPLAY` accesible desde el nodo de cálculo. El lanzador usa el reenvío X11 de Slurm si está habilitado. Si la sesión gráfica autorizada ya expone `DISPLAY` al nodo, configurad `MD_X11=existing`. Aseguraos de que la pantalla y cualquier sesión remota quedan dentro del entorno autorizado para datos del paciente. [Opciones X11 de Slurm](https://slurm.schedmd.com/srun.html#OPT_x11)
2. Activad un entorno Python 3.11 con Tcl/Tk, las dependencias de [requirements.txt](requirements.txt) y PyTorch con CUDA compatible con el nodo. Si falta alguna dependencia, preparad el entorno antes del trabajo, con los módulos o las ruedas locales aprobadas. Pydicom lee DICOM sin comprimir. Si la serie usa una sintaxis comprimida, instalad en ese entorno el códec que corresponda, por ejemplo `pylibjpeg` y `pylibjpeg-openjpeg` para JPEG 2000.
3. Desde la raíz de la copia local del repositorio en MareNostrum, ajustad las rutas y los recursos. Usad los pesos **whole-body** de MuscleMap ya instalados y el JSON de esa misma versión. Por defecto se busca el JSON junto al fichero `.pth`, con el mismo nombre base. `MD_CONFIG` permite indicar otra ruta. [Formato del modelo oficial](https://github.com/MuscleMap/MuscleMap/blob/2.0/scripts/mm_segment.py)

   ```bash
   export MD_ACCOUNT='cuenta_del_proyecto'
   export MD_PARTITION='particion_GPU_asignada'
   export MD_GPU='gpu:1'
   export MD_TIME='00:30:00'
   export MD_CASES_ROOT='/ruta/autorizada/Muscle Decode/Muscle Decode/casos'
   export MD_WEIGHTS='/ruta/pesos/contrast_agnostic_wholebody_model.pth'
   # Si la cuenta lo necesita, definid también MD_QOS con la QoS asignada.
   # Opcionales: MD_CONFIG, MD_PYTHON, MD_CPUS y MD_X11.
   bash slurm/muscle_decode.sh development
   ```

   El script solicita un nodo y una tarea con `srun` interactivo. La GPU predeterminada es una y `MD_CPUS` vale 20. Si hace falta ajustar partición, QoS o CPU por GPU, usad los valores asignados al proyecto en el portal de BSC. Cerrad el visor para terminar el trabajo. [Guía de Slurm del BSC AI Factory](https://bscaif.acnca.pt/docs/hpc-basics/slurm-basics/)

   Si la serie de desarrollo está en una carpeta independiente, configurad `MD_DEV_SERIES_DIR` con su ruta absoluta. En desarrollo, esta variable tiene prioridad sobre `MD_CASES_ROOT`. En evaluación se sigue usando `MD_CASES_ROOT` para localizar el caso reservado.

4. Comprobad que el selector muestra la serie o series compatibles. En la copia local hay 48 archivos candidatos. El visor muestra cuántos cortes tiene cada serie, la distancia entre los extremos y el paso mediano y máximo. Recorred ambos extremos con el deslizador. Confirmad visualmente la cobertura de muslo y de ambos lados y elegid un corte a media altura. El visor empieza en el centro físico de la serie como punto de partida.
5. Marcad **Cobertura revisada y corte de medio muslo** y pulsad **Proponer contornos en GPU**. Tras el mensaje **GPU completada**, contrastad las seis filas y sus colores con la imagen. Los marcadores **Izq.** y **Der.** indican el lado del paciente. **Revisar lado** indica que los centros de dos máscaras contralaterales aparecen invertidos según la geometría DICOM.
6. Desmarcad **Mostrar contornos** para revisar el corte original, o usad la casilla de un músculo para ocultarlo por separado. Asignad **Evaluable**, **No evaluable: fuera de campo** o **No evaluable: borde dudoso** para cada lado. **Sin propuesta** indica una máscara vacía y requiere revisión. La vista y los estados de revisión pertenecen al corte seleccionado. Si cambiáis de corte, confirmad la cobertura y calculad nuevamente.

La prueba técnica habrá funcionado si el visor abre la serie, permite recorrerla en orden físico, y completa la inferencia CUDA con los contornos en su sitio al alternar la superposición. La revisión experta determina cuáles de los seis bordes son aceptables.

Si la sesión gráfica todavía no está disponible, los mismos ajustes permiten comprobar la lectura y la inferencia en el centro físico de una única serie de desarrollo. Esta comprobación descarta las máscaras en memoria después de verificar su alineación y presenta solo un mensaje técnico.

```bash
bash slurm/muscle_decode.sh development --gpu-check
```

## Preparación del entorno sin conexión

`slurm/preparar_mn5.sh descargar` prepara el paquete de software público `mn5-deps` desde una máquina Linux x86-64 con Python 3.12 y acceso a Internet. Incluye la variante CUDA 12.4 de PyTorch y los pesos y el JSON públicos del modelo MuscleMap *whole-body* 1.3. Usad esta copia de los pesos si coincide con la versión elegida para el desarrollo. Tras transferir el paquete al repositorio de MareNostrum, cargad los módulos `intel`, `mkl` y `python/3.12.1` y ejecutad `bash slurm/preparar_mn5.sh instalar`. El script instala desde las ruedas locales en `.venv-mn5` y comprueba las importaciones. Podéis usar `MD_BUNDLE_DIR` para indicar otra ubicación para el paquete. [Variantes de PyTorch](https://pytorch.org/get-started/previous-versions/), [configuración de MuscleMap 2.0](https://github.com/MuscleMap/MuscleMap/blob/2.0/scripts/mm_util.py)

## Geometría e inferencia

- El lector agrupa por `SeriesInstanceUID` y ordena por la proyección de `ImagePositionPatient` sobre la normal derivada de `ImageOrientationPatient`. Usa `PixelSpacing` para conservar las proporciones. Admite RM DICOM clásica de cortes individuales, con geometría homogénea, sin posiciones duplicadas y hasta 20° de oblicuidad respecto al plano axial. El alcance y las separaciones se calculan entre centros de corte. El visor conserva la matriz y la orientación originales.
- La red 2D UNet de MuscleMap recibe únicamente el corte confirmado. El adaptador lo orienta a RAS, reescala en el plano con el espaciado del JSON, normaliza la señal, recorta y aplica la inferencia deslizante de MONAI en CUDA. Invierte las transformaciones de las puntuaciones antes de asignar las etiquetas y verifica forma y afín frente al original. El adaptador normaliza el corte individual y prescinde del filtrado de componentes que la herramienta oficial aplica a todo el volumen. [Implementación de MuscleMap 2.0](https://github.com/MuscleMap/MuscleMap/blob/2.0/scripts/mm_segment.py)
- Los DICOM y la referencia experta se abren en modo lectura. La ventana se dibuja desde memoria con Tk y Pillow. El trabajo lee los pesos locales sin usar el descargador de MuscleMap. Las imágenes, máscaras, decisiones y métricas individuales viven en memoria y se descartan al cerrar. El lanzador evita el fichero de salida de Slurm, desactiva la caché CUDA en disco y deshabilita los volcados de memoria. El programa presenta mensajes operativos genéricos en la terminal. Si veis texto incrustado en una imagen, cerrad el visor y avisad a la organización.

## Evaluación cuando haya contornos expertos

Usad una referencia autorizada, preparada por el equipo de anotación dentro de su entorno. Debe ser un `.npz` NumPy sin objetos Python con los siguientes campos.

| Campo | Contenido |
|---|---|
| `series_uid`, `sop_uid` | Cadenas escalares con los identificadores DICOM de la serie reservada y del corte anotado. |
| `status_<código>` | Una cadena escalar por músculo y lado. Valores `evaluable`, `out_of_field` o `uncertain`. |
| `mask_<código>` | Para cada estado `evaluable`, una máscara binaria no vacía, con forma `(Rows, Columns)`, en el orden de filas y columnas del DICOM original. Omitid este campo para los dos estados no evaluables. |

| Músculo | Izquierdo | Derecho |
|---|---:|---:|
| Recto femoral | 7131 | 7132 |
| Vasto lateral | 7101 | 7102 |
| Grácil | 7151 | 7152 |

Con los mismos ajustes de ejecución, indicad la referencia de solo lectura y arrancad el modo reservado.

```bash
export MD_EXPERT_NPZ='/ruta/autorizada/referencia_experta.npz'
bash slurm/muscle_decode.sh evaluation
```

El visor abre el corte experto exacto. Podéis recorrer la serie para comprobar la cobertura. La inferencia se habilita en el corte fijado por los dos UID, una vez comprobada la forma de las máscaras. Revisad las seis propuestas y pulsad **Comparar con referencia experta**. La ventana muestra Dice por músculo y lado y los recuentos de omisiones, no evaluables en la referencia y no evaluables en la revisión.

Dice es dos veces el área de intersección dividida por la suma de las áreas. Se muestra si la referencia y la revisión permiten evaluar el músculo. Una máscara propuesta vacía ante una referencia evaluable cuenta como omisión incluso si la revisión marca ese músculo como no evaluable. Si ambas valoraciones lo consideran evaluable, la omisión recibe Dice 0. En los casos no evaluables se muestra un guion en lugar del Dice.

## Pruebas y verificaciones pendientes

```bash
python -B -m unittest discover -s tests -v
```

Las pruebas usan geometrías, máscaras y cabeceras sintéticas. Comprueban agrupación de series, orden espacial, lateralidad, vuelta a la matriz original, correspondencia de la referencia y cálculo de Dice y recuentos. La prueba de agrupación requiere pydicom y la de realineamiento requiere PyTorch, MONAI y nibabel. Ambas funcionan sin GPU.

La ejecución real debe confirmar los UID y la cobertura efectivos de `tk2`, el códec de los DICOM, la disponibilidad de la sesión gráfica y CUDA, la compatibilidad de los pesos y su JSON, y el ajuste anatómico de las propuestas. El Dice del paciente reservado queda pendiente de la referencia experta correspondiente.
