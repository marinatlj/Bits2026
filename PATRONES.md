# Patrones publicados de RM muscular

Primera selección manual de 20 PDF del directorio Información. Las fichas de
`muscledecode/patterns.json` resumen grupos y subtipos, con rutas relativas, SHA-256
y páginas del PDF numeradas desde 1. No contienen copias de los artículos.
Las listas indican afectación mayor y menor **relativa** en las cohortes descritas.
No son estimaciones de sensibilidad ni una revisión sistemática. Verificar los
patrones con especialistas antes de cualquier uso clínico.

## Comparaciones automáticas de señal T1

Integración selectiva de la rama codex/gradacion-infiltracion-grasa (a56322a).
El campo fat_infiltration de cada hallazgo contiene el grado exploratorio de la
serie, los píxeles brillantes, el intervalo de sensibilidad al umbral y el corte
representativo. Los cortes de una misma serie se ponderan por píxeles para el
grado. No se convierte el grado global en una anotación por corte.

El visor muestra la señal brillante en amarillo y los bordes recuperados en cian.
No se recuperan huecos usando vecinos separados por saltos de adquisición.
Los contrastes automáticos usan la media de porcentajes por corte, con igual
peso por corte, en al menos dos cortes contiguos comunes del mismo lado con controles
de identificación, confianza y acuerdo. Solo se indica el sentido si las bandas
de sensibilidad al umbral quedan separadas. No se interpreta el recuento de
comparaciones como probabilidad o diagnóstico. Los contrastes no sustituyen
la valoración del patrón anatómico completo, la edad o la fase de la enfermedad.

Dixon requiere un NIfTI local ya registrado y la unidad correcta. La coincidencia
de geometría no demuestra por sí sola el registro anatómico. Para validar el
conjunto adulto por separado, usar tools/eval_dixon.py --root con la carpeta
extraída o definir MD_ADULT_VALIDATION antes de iniciar el visor. Se conserva
tools/eval_myosegmentum.py para el benchmark de segmentación de Joel.

### Estabilidad y cobertura

El grado central queda visible. Se marca para revisión si cambia al mover el
umbral, retirar un píxel periférico, omitir un corte o recuperar el contorno.
Esas estimaciones quedan fuera de la tabla automática. Cada par muscular
cuenta una vez. Los tramos separados por saltos de adquisición se analizan
por separado. Solo se indica un sentido cuando coincide en todos los cortes
de cada tramo válido y entre lados disponibles. La comparación queda
indeterminada ante discrepancias o bandas solapadas. Los datos ausentes
se muestran aparte. Un solo lado puede aportar evidencia. Los recuentos
no son independientes y no se ordenan como diagnósticos.

Para reproducir el control de adultos, ejecutar
`third_party/joel/Scripts/python -B tools/check_adults.py RUTA_ZIP --proxy`.
Solo admite el paquete público indicado. La suma de señales Dixon por índice
es exploratoria, sin registro físico garantizado. Se usan máscaras manuales.
El código de salida comprueba la reproducción del CSV, no la validez clínica.

## Grados revisados independientes

En memoria, antes de llamar a `present`, aportar `result["fat"]` por etiqueta
entera de MuscleMap. Ejemplo inventado para una escala ordinal de 0 a 4 en la
que a mayor número, mayor infiltración. Confirmar con el equipo la versión exacta
y la rúbrica antes de usarla. No convertir automáticamente porcentajes ni grados
con subcategorías.

```python
result["fat"] = {
    label: [dict(slice=12, grade=2, scale="Mercuri-0-4",
                 basis="Ejemplo de lectura manual", reviewed=True)]
}
```

`slice` parte de cero. `reviewed=True` requiere revisión humana explícita.
El módulo de predicción debe omitirlo o dejarlo en False por defecto. Los
grados antiguos de texto se siguen mostrando por separado. La comparación
exige un par de etiquetas distintas identificadas, mismo lado, corte y escala,
una lectura admisible por músculo y controles locales de confianza y acuerdo.
Excluye cortes planos o con valores no finitos. Dos botones permiten revisar
la evidencia de cada par. Las combinaciones son una ayuda exploratoria, no
comparaciones validadas individualmente por los autores. No se suman los pares
ni se cuentan cortes repetidos como casos independientes. SMA y TK2 quedan
descriptivas por agrupación muscular y población de referencia, respectivamente.

## Antes de estimar probabilidades

Definir clases, subtipos y una salida de abstención para casos fuera del catálogo.
Reunir diagnósticos de referencia y mediciones comparables en una cohorte
representativa autorizada. Separar entrenamiento, calibración y prueba por
paciente, sin reutilizar cortes de una persona entre conjuntos. Evaluar
discriminación y calibración por clase, Brier, incertidumbre y cobertura en
pacientes nuevos. Documentar la prevalencia y el manejo de valores faltantes.
Sin ello, normalizar coincidencias al 100 % induciría una precisión falsa.

Pruebas sintéticas desde la raíz del proyecto con el entorno local

```powershell
third_party\joel\Scripts\python -B -m unittest tools.test_literature tools.test_report
```
