# Prototipo de IA para daltonismo

Proyecto de investigación experimental sobre diferenciación cromática estimada en imágenes de baja iluminación mediante Zero-DCE++ y corrección adaptativa. Se evalúan 15 escenas de LOL-v2-real y simulaciones de protanopía y deuteranopía.

## Entorno registrado
Python 3.11.9, Windows, PyTorch CPU. Las versiones de requirements.txt proceden del entorno original; la instalación desde cero no ha sido comprobada.

## Preparación
Desde la raíz del repositorio, en PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Ejecutar descargar_dataset.py solo si faltan las imágenes necesarias.
```

El script descarga el conjunto Test de https://huggingface.co/datasets/pkrushith/lolv2-real. Revisar sus condiciones de uso. Para Zero-DCE++, consultar https://li-chongyi.github.io/Proj_Zero-DCE++.html y obtener el código y pesos originales conforme a sus condiciones. Se esperan `Zero-DCE_extension/Zero-DCE++/model.py` y `Zero-DCE_extension/Zero-DCE++/snapshots_Zero_DCE++/Epoch99.pth`. Consultar las condiciones de redistribución de estos recursos antes de compartirlos.

## Evaluación final
Se incluyen los CSV originales de selección, regiones y resultados. Conservar una copia antes de ejecutar, pues los scripts pueden sobrescribir resultados.

```powershell
.\.venv\Scripts\python.exe evaluar_15_zero_dce.py
.\.venv\Scripts\python.exe evaluar_15_clahe.py
.\.venv\Scripts\python.exe evaluar_tratamientos_finales_corregido.py
.\.venv\Scripts\python.exe evaluar_rendimiento_prototipo.py
```

R: iluminación normal + daltonización convencional; A: baja iluminación + daltonización convencional; B: CLAHE + daltonización convencional; C: Zero-DCE++ + corrección adaptativa. La evaluación final calcula CIEDE2000 y Wilcoxon con Holm. El script de rendimiento usa tres repeticiones; la comparación de afinidad de CPU requiere configurar y verificar por separado los procesadores disponibles.

Los demás scripts se conservan como historial experimental, no como una secuencia obligatoria. Los CSV incluidos no sustituyen la ejecución independiente. No se ha validado una mejora perceptual en participantes humanos ni la ejecución en hardware de borde real.

## Créditos
Zero-DCE++ y LOL-v2-real son recursos de terceros. Consultar sus fuentes y citar sus trabajos originales. La publicación del código propio debe respetar las normas académicas y declarar la asistencia de IA cuando corresponda. No se concede una licencia nueva sobre recursos de terceros.

## Entrega académica

Esta carpeta complementa el informe de investigación mediante
el código fuente y las evidencias experimentales.

### Contenido

- Código fuente Python.
- 15 imágenes de baja iluminación y 15 imágenes de referencia.
- Resultados de CLAHE y Zero-DCE++.
- Resultados de corrección cromática.
- Evaluaciones CIEDE2000, PSNR y SSIM.
- Pruebas estadísticas de Wilcoxon con ajuste de Holm.
- Resultados de rendimiento computacional.
- Reporte visual compacto de las 15 escenas.
- Gráficos y archivos CSV experimentales.

### Verificación técnica

Se verificaron las importaciones de las bibliotecas en el
entorno original con Python 3.11.9, la carga del modelo
Zero-DCE++ y el procesamiento de la imagen 00768.png desde
la carpeta de entrega, obteniendo valores de salida finitos.

No se ha comprobado una instalación independiente desde cero
ni se han repetido todos los experimentos.

### Recursos externos

El README original de Zero-DCE++ se conserva en la carpeta
Zero-DCE_extension. Su código está destinado a investigación
académica bajo las condiciones indicadas por sus autores.

La inclusión de imágenes y pesos de terceros está sujeta
a sus respectivas condiciones de redistribución.

Los resultados corresponden a simulaciones computacionales
de protanopía y deuteranopía, no a pruebas con participantes
humanos.

## Entrega académica

Esta carpeta complementa el informe de investigación mediante
el código fuente y las evidencias experimentales.

### Contenido

- Código fuente Python.
- 15 imágenes de baja iluminación y 15 imágenes de referencia.
- Resultados de CLAHE y Zero-DCE++.
- Resultados de corrección cromática.
- Evaluaciones CIEDE2000, PSNR y SSIM.
- Pruebas estadísticas de Wilcoxon con ajuste de Holm.
- Resultados de rendimiento computacional.
- Reporte visual compacto de las 15 escenas.
- Gráficos y archivos CSV experimentales.

### Verificación técnica

Se verificaron las importaciones de las bibliotecas en el
entorno original con Python 3.11.9, la carga del modelo
Zero-DCE++ y el procesamiento de la imagen 00768.png desde
la carpeta de entrega, obteniendo valores de salida finitos.

No se ha comprobado una instalación independiente desde cero
ni se han repetido todos los experimentos.

### Recursos externos

El README original de Zero-DCE++ se conserva en la carpeta
Zero-DCE_extension. Su código está destinado a investigación
académica bajo las condiciones indicadas por sus autores.

La inclusión de imágenes y pesos de terceros está sujeta
a sus respectivas condiciones de redistribución.

Los resultados corresponden a simulaciones computacionales
de protanopía y deuteranopía, no a pruebas con participantes
humanos.

## Entrega académica

Esta carpeta complementa el informe de investigación mediante
el código fuente y las evidencias experimentales.

### Contenido

- Código fuente Python.
- 15 imágenes de baja iluminación y 15 imágenes de referencia.
- Resultados de CLAHE y Zero-DCE++.
- Resultados de corrección cromática.
- Evaluaciones CIEDE2000, PSNR y SSIM.
- Pruebas estadísticas de Wilcoxon con ajuste de Holm.
- Resultados de rendimiento computacional.
- Reporte visual compacto de las 15 escenas.
- Gráficos y archivos CSV experimentales.

### Verificación técnica

Se verificaron las importaciones de las bibliotecas en el
entorno original con Python 3.11.9, la carga del modelo
Zero-DCE++ y el procesamiento de la imagen 00768.png desde
la carpeta de entrega, obteniendo valores de salida finitos.

No se ha comprobado una instalación independiente desde cero
ni se han repetido todos los experimentos.

### Recursos externos

El README original de Zero-DCE++ se conserva en la carpeta
Zero-DCE_extension. Su código está destinado a investigación
académica bajo las condiciones indicadas por sus autores.

La inclusión de imágenes y pesos de terceros está sujeta
a sus respectivas condiciones de redistribución.

Los resultados corresponden a simulaciones computacionales
de protanopía y deuteranopía, no a pruebas con participantes
humanos.

