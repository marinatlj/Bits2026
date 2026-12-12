# Patrones publicados de RM muscular

Primera selección manual de 11 PDF del directorio Información. Las fichas de
`muscledecode/patterns.json` resumen grupos y subtipos, con rutas relativas, SHA-256
y páginas del PDF numeradas desde 1. No contienen copias de los artículos.
Las listas indican afectación mayor y menor **relativa** en las cohortes descritas.
No son estimaciones de sensibilidad ni una revisión sistemática. Verificar los
patrones con especialistas antes de cualquier uso clínico.

## Integración propuesta para infiltración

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
