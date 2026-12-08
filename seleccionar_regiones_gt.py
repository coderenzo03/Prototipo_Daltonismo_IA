
from pathlib import Path
import csv

import cv2
import numpy as np

# ==========================================
# 1. CONFIGURACION
# ==========================================

BASE = Path(__file__).resolve().parent

RUTA_GT = (
    BASE / "dataset_lol_v2"
    / "Test" / "GT" / "00756.png"
)

RUTA_MEJORADA = (
    BASE / "resultados_ia"
    / "evaluacion_15"
    / "imagenes_mejoradas"
    / "00756.png"
)

SALIDA = (
    BASE / "resultados_cromaticos"
    / "prueba_piloto"
    / "regiones_gt"
)

SALIDA.mkdir(parents=True, exist_ok=True)

# Coordenadas candidatas en la imagen GT.
# Son provisionales y deben revisarse visualmente.
# Cada region utiliza un recorte de 7 x 7 pixeles.

REGIONES = [
    {"region": "R1", "x": 360, "y": 205, "radio": 3,
     "color_aparente": "rojizo"},
    {"region": "R2", "x": 463, "y": 269, "radio": 3,
     "color_aparente": "verdoso"},
    {"region": "R3", "x": 237, "y": 143, "radio": 3,
     "color_aparente": "amarillento"},
    {"region": "R4", "x": 332, "y": 154, "radio": 3,
     "color_aparente": "grisaceo"},
{"region": "R5", "x": 287, "y": 277, "radio": 3,
 "color_aparente": "rojizo"},
{"region": "R6", "x": 502, "y": 96, "radio": 3,
 "color_aparente": "grisaceo"}
]

# ==========================================
# 2. CARGAR IMAGENES
# ==========================================

gt = cv2.imread(str(RUTA_GT))
mejorada = cv2.imread(str(RUTA_MEJORADA))

if gt is None:
    raise FileNotFoundError(
        f"No se encontro la imagen GT: {RUTA_GT}"
    )

if mejorada is None:
    raise FileNotFoundError(
        f"No se encontro la imagen mejorada: {RUTA_MEJORADA}"
    )

alto_gt, ancho_gt = gt.shape[:2]
alto_mej, ancho_mej = mejorada.shape[:2]

print("=" * 60)
print("SELECCION DE REGIONES CROMATICAS DESDE GT")
print("=" * 60)

print(f"GT: {ancho_gt} x {alto_gt}")
print(f"Mejorada: {ancho_mej} x {alto_mej}")

# Las imagenes deben representar la misma escena.
# Si la mejorada fue recortada, usamos la zona comun
# superior izquierda. No se redimensionan coordenadas.

ancho_comun = min(ancho_gt, ancho_mej)
alto_comun = min(alto_gt, alto_mej)

gt = gt[:alto_comun, :ancho_comun]
mejorada = mejorada[:alto_comun, :ancho_comun]

print(
    f"Zona comun utilizada: "
    f"{ancho_comun} x {alto_comun}"
)

# ==========================================
# 3. COMPROBAR COORDENADAS
# ==========================================

for region in REGIONES:
    x = region["x"]
    y = region["y"]
    radio = region["radio"]

    if (
        x - radio < 0
        or y - radio < 0
        or x + radio >= ancho_comun
        or y + radio >= alto_comun
    ):
        raise ValueError(
            f"Region fuera de rango: {region['region']}"
        )

# ==========================================
# 4. DIBUJAR REGIONES
# ==========================================

def dibujar_regiones(imagen):
    resultado = imagen.copy()

    for region in REGIONES:
        x = region["x"]
        y = region["y"]
        radio = region["radio"]

        cv2.rectangle(
            resultado,
            (x - radio, y - radio),
            (x + radio, y + radio),
            (0, 255, 255),
            1
        )

        cv2.circle(
            resultado,
            (x, y),
            2,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            resultado,
            region["region"],
            (x + 7, y - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA
        )

    return resultado


gt_marcada = dibujar_regiones(gt)
mejorada_marcada = dibujar_regiones(mejorada)

# ==========================================
# 5. GUARDAR IMAGENES
# ==========================================

RUTA_GT_MARCADA = SALIDA / "00756_gt_regiones.png"

RUTA_MEJORADA_MARCADA = (
    SALIDA / "00756_mejorada_regiones.png"
)

cv2.imwrite(
    str(RUTA_GT_MARCADA),
    gt_marcada
)

cv2.imwrite(
    str(RUTA_MEJORADA_MARCADA),
    mejorada_marcada
)

# ==========================================
# 6. GUARDAR COORDENADAS
# ==========================================

RUTA_CSV = SALIDA / "00756_regiones_gt.csv"

with open(
    RUTA_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    columnas = [
        "region",
        "x",
        "y",
        "radio",
        "color_aparente"
    ]

    escritor = csv.DictWriter(
        archivo,
        fieldnames=columnas
    )

    escritor.writeheader()
    escritor.writerows(REGIONES)

# ==========================================
# 7. RESUMEN
# ==========================================

print("\nREGIONES PROPUESTAS")

for region in REGIONES:
    print(
        f"{region['region']} | "
        f"({region['x']}, {region['y']}) | "
        f"{region['color_aparente']}"
    )

print("\nARCHIVOS GENERADOS")
print(RUTA_GT_MARCADA)
print(RUTA_MEJORADA_MARCADA)
print(RUTA_CSV)

print("\nSELECCION PRELIMINAR FINALIZADA")
print(
    "Revisar visualmente las regiones antes "
    "de utilizarlas en la evaluacion."
)
