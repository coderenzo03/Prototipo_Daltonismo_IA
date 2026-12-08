
from pathlib import Path
import csv
from itertools import combinations

import numpy as np
from PIL import Image
from skimage.color import rgb2lab, deltaE_ciede2000

# ==========================================
# 1. CONFIGURACION
# ==========================================

BASE = Path(__file__).resolve().parent

RUTA_IMAGEN = (
    BASE / "resultados_ia"
    / "evaluacion_15"
    / "imagenes_mejoradas"
    / "00756.png"
)

CARPETA = (
    BASE / "resultados_cromaticos"
    / "prueba_piloto"
)

RUTA_REGIONES = CARPETA / "00756_regiones_candidatas.csv"

# ==========================================
# 2. CARGAR IMAGEN Y COORDENADAS
# ==========================================

imagen = np.asarray(
    Image.open(RUTA_IMAGEN).convert("RGB"),
    dtype=np.uint8
)

regiones = []

with open(RUTA_REGIONES, newline="", encoding="utf-8") as archivo:
    lector = csv.DictReader(archivo)

    for fila in lector:
        regiones.append({
            "nombre": fila["region"],
            "x": int(fila["x"]),
            "y": int(fila["y"]),
            "radio": int(fila["radio"])
        })

# ==========================================
# 3. CALCULAR RGB PROMEDIO
# ==========================================

colores = {}

print("=" * 55)
print("ANALISIS DE REGIONES CROMATICAS")
print("=" * 55)

for region in regiones:
    nombre = region["nombre"]
    x = region["x"]
    y = region["y"]
    radio = region["radio"]

    recorte = imagen[
        y - radio:y + radio + 1,
        x - radio:x + radio + 1
    ]

    rgb = np.mean(
        recorte.astype(np.float32),
        axis=(0, 1)
    )

    colores[nombre] = rgb

    print(
        f"{nombre}: RGB promedio = "
        f"({rgb[0]:.2f}, {rgb[1]:.2f}, {rgb[2]:.2f})"
    )

# ==========================================
# 4. CALCULAR DIFERENCIAS CROMATICAS
# ==========================================

print("\nDIFERENCIAS CROMATICAS ENTRE REGIONES")
print("-" * 55)

resultados = []

for nombre_a, nombre_b in combinations(colores.keys(), 2):

    rgb_a = colores[nombre_a] / 255.0
    rgb_b = colores[nombre_b] / 255.0

    lab_a = rgb2lab(
        rgb_a.reshape(1, 1, 3)
    )

    lab_b = rgb2lab(
        rgb_b.reshape(1, 1, 3)
    )

    diferencia = float(
        deltaE_ciede2000(lab_a, lab_b)[0, 0]
    )

    resultados.append([
        nombre_a,
        nombre_b,
        round(diferencia, 4)
    ])

    print(
        f"{nombre_a} - {nombre_b}: "
        f"Delta E00 = {diferencia:.4f}"
    )

# ==========================================
# 5. GUARDAR RESULTADOS
# ==========================================

RUTA_CSV = CARPETA / "00756_diferencias_regiones.csv"

with open(RUTA_CSV, "w", newline="", encoding="utf-8") as archivo:
    escritor = csv.writer(archivo)

    escritor.writerow([
        "region_a",
        "region_b",
        "delta_e00"
    ])

    escritor.writerows(resultados)

print("\n" + "=" * 55)
print("ANALISIS FINALIZADO")
print("=" * 55)

print("Regiones analizadas:", len(regiones))
print("Pares comparados:", len(resultados))
print("CSV guardado en:", RUTA_CSV)
