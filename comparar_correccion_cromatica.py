
from pathlib import Path
from itertools import combinations
import csv

import numpy as np
from PIL import Image
from skimage.color import rgb2lab, deltaE_ciede2000

# ==========================================
# 1. CONFIGURACION
# ==========================================

BASE = Path(__file__).resolve().parent

CARPETA = (
    BASE / "resultados_cromaticos"
    / "prueba_piloto"
)

ARCHIVO_REGIONES = (
    CARPETA / "00756_regiones_candidatas.csv"
)

TIPOS = ["protanopia", "deuteranopia"]

# ==========================================
# 2. CARGAR REGIONES
# ==========================================

regiones = []

with open(
    ARCHIVO_REGIONES,
    newline="",
    encoding="utf-8"
) as archivo:

    lector = csv.DictReader(archivo)

    for fila in lector:
        regiones.append({
            "nombre": fila["region"],
            "x": int(fila["x"]),
            "y": int(fila["y"]),
            "radio": int(fila["radio"])
        })

if len(regiones) != 6:
    raise ValueError(
        "Se esperaban exactamente 6 regiones."
    )

# ==========================================
# 3. FUNCIONES
# ==========================================

def cargar_imagen(ruta):
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontro: {ruta}"
        )

    return np.asarray(
        Image.open(ruta).convert("RGB"),
        dtype=np.uint8
    )


def obtener_colores(imagen):
    colores = {}

    alto, ancho = imagen.shape[:2]

    for region in regiones:
        nombre = region["nombre"]
        x = region["x"]
        y = region["y"]
        radio = region["radio"]

        if (
            x - radio < 0
            or y - radio < 0
            or x + radio >= ancho
            or y + radio >= alto
        ):
            raise ValueError(
                f"Region fuera de la imagen: {nombre}"
            )

        recorte = imagen[
            y - radio:y + radio + 1,
            x - radio:x + radio + 1
        ]

        colores[nombre] = np.mean(
            recorte.astype(np.float32),
            axis=(0, 1)
        )

    return colores


def calcular_delta_e(rgb_a, rgb_b):
    rgb_a = np.asarray(
        rgb_a, dtype=np.float64
    ).reshape(1, 1, 3) / 255.0

    rgb_b = np.asarray(
        rgb_b, dtype=np.float64
    ).reshape(1, 1, 3) / 255.0

    lab_a = rgb2lab(rgb_a)
    lab_b = rgb2lab(rgb_b)

    return float(
        deltaE_ciede2000(
            lab_a, lab_b
        )[0, 0]
    )


# ==========================================
# 4. EVALUAR PROTANOPIA Y DEUTERANOPIA
# ==========================================

resultados = []

print("=" * 60)
print("COMPARACION CROMATICA - PRUEBA PILOTO")
print("=" * 60)

for tipo in TIPOS:

    ruta_antes = (
        CARPETA /
        f"00756_sin_correccion_{tipo}.png"
    )

    ruta_despues = (
        CARPETA /
        f"00756_corregida_simulada_{tipo}.png"
    )

    imagen_antes = cargar_imagen(ruta_antes)
    imagen_despues = cargar_imagen(ruta_despues)

    if imagen_antes.shape != imagen_despues.shape:
        raise ValueError(
            f"Dimensiones diferentes en {tipo}"
        )

    colores_antes = obtener_colores(
        imagen_antes
    )

    colores_despues = obtener_colores(
        imagen_despues
    )

    print(f"\n{tipo.upper()}")
    print("-" * 60)

    for region_a, region_b in combinations(
        colores_antes.keys(), 2
    ):

        antes = calcular_delta_e(
            colores_antes[region_a],
            colores_antes[region_b]
        )

        despues = calcular_delta_e(
            colores_despues[region_a],
            colores_despues[region_b]
        )

        cambio = despues - antes

        resultados.append({
            "tipo": tipo,
            "region_a": region_a,
            "region_b": region_b,
            "delta_e_antes": round(antes, 4),
            "delta_e_despues": round(despues, 4),
            "cambio": round(cambio, 4)
        })

        print(
            f"{region_a}-{region_b}: "
            f"{antes:.4f} -> {despues:.4f} "
            f"({cambio:+.4f})"
        )

# ==========================================
# 5. GUARDAR CSV
# ==========================================

RUTA_CSV = (
    CARPETA /
    "00756_comparacion_cromatica.csv"
)

with open(
    RUTA_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    columnas = [
        "tipo",
        "region_a",
        "region_b",
        "delta_e_antes",
        "delta_e_despues",
        "cambio"
    ]

    escritor = csv.DictWriter(
        archivo,
        fieldnames=columnas
    )

    escritor.writeheader()
    escritor.writerows(resultados)

# ==========================================
# 6. RESUMEN
# ==========================================

print("\n" + "=" * 60)
print("RESUMEN FINAL")
print("=" * 60)

for tipo in TIPOS:

    datos = [
        r for r in resultados
        if r["tipo"] == tipo
    ]

    promedio_antes = np.mean([
        r["delta_e_antes"]
        for r in datos
    ])

    promedio_despues = np.mean([
        r["delta_e_despues"]
        for r in datos
    ])

    aumentos = sum(
        r["cambio"] > 0
        for r in datos
    )

    disminuciones = sum(
        r["cambio"] < 0
        for r in datos
    )

    print(f"\n{tipo.upper()}")
    print(f"Pares evaluados: {len(datos)}")
    print(f"Delta E00 antes: {promedio_antes:.4f}")
    print(f"Delta E00 despues: {promedio_despues:.4f}")
    print(
        f"Cambio promedio: "
        f"{promedio_despues - promedio_antes:+.4f}"
    )
    print(f"Pares con aumento: {aumentos}")
    print(f"Pares con disminucion: {disminuciones}")

print("\nArchivo guardado en:")
print(RUTA_CSV)

print(
    "\nNOTA: Esta evaluacion mide diferencias "
    "cromaticas simuladas, no demuestra "
    "mejoras perceptuales en personas."
)
