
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

CARPETA = (
    BASE / "resultados_cromaticos"
    / "prueba_piloto"
    / "regiones_gt"
)

ARCHIVO_REGIONES = (
    CARPETA / "00756_regiones_gt.csv"
)

ARCHIVO_SALIDA = (
    CARPETA / "00756_comparacion_media_mediana.csv"
)

# ==========================================
# 2. FUNCIONES
# ==========================================

def cargar_imagen(ruta):
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontro la imagen: {ruta}"
        )

    return np.asarray(
        Image.open(ruta).convert("RGB"),
        dtype=np.uint8
    )


def cargar_regiones():
    if not ARCHIVO_REGIONES.is_file():
        raise FileNotFoundError(
            f"No se encontro: {ARCHIVO_REGIONES}"
        )

    regiones = []

    with open(
        ARCHIVO_REGIONES,
        newline="",
        encoding="utf-8"
    ) as archivo:

        lector = csv.DictReader(archivo)

        for fila in lector:
            regiones.append({
                "region": fila["region"],
                "x": int(fila["x"]),
                "y": int(fila["y"]),
                "radio": int(fila["radio"])
            })

    if len(regiones) != 6:
        raise ValueError(
            "Se esperaban exactamente 6 regiones."
        )

    return regiones


def obtener_colores(imagen, regiones):
    colores_media = {}
    colores_mediana = {}

    alto, ancho = imagen.shape[:2]

    for region in regiones:
        nombre = region["region"]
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
                f"Region fuera de rango: {nombre}"
            )

        recorte = imagen[
            y - radio:y + radio + 1,
            x - radio:x + radio + 1
        ]

        pixeles = recorte.reshape(
            -1, 3
        ).astype(np.float64)

        colores_media[nombre] = np.mean(
            pixeles,
            axis=0
        )

        colores_mediana[nombre] = np.median(
            pixeles,
            axis=0
        )

    return colores_media, colores_mediana


def calcular_delta_e(rgb_a, rgb_b):
    a = np.asarray(
        rgb_a,
        dtype=np.float64
    ).reshape(1, 1, 3) / 255.0

    b = np.asarray(
        rgb_b,
        dtype=np.float64
    ).reshape(1, 1, 3) / 255.0

    return float(
        deltaE_ciede2000(
            rgb2lab(a),
            rgb2lab(b)
        )[0, 0]
    )


# ==========================================
# 3. CARGAR DATOS
# ==========================================

gt = cargar_imagen(RUTA_GT)
mejorada = cargar_imagen(RUTA_MEJORADA)
regiones = cargar_regiones()

alto_comun = min(
    gt.shape[0],
    mejorada.shape[0]
)

ancho_comun = min(
    gt.shape[1],
    mejorada.shape[1]
)

gt = gt[:alto_comun, :ancho_comun]
mejorada = mejorada[:alto_comun, :ancho_comun]

imagenes = {
    "GT": gt,
    "Zero-DCE++": mejorada
}

resultados = []

print("=" * 65)
print("COMPARACION CROMATICA: MEDIA VS MEDIANA")
print("=" * 65)

print("Imagen: 00756.png")
print(f"Zona comun: {ancho_comun} x {alto_comun}")
print("Regiones:", len(regiones))

# ==========================================
# 4. CALCULAR DIFERENCIAS
# ==========================================

for nombre_imagen, imagen in imagenes.items():

    colores_media, colores_mediana = obtener_colores(
        imagen,
        regiones
    )

    print("\n" + "=" * 65)
    print(nombre_imagen)
    print("=" * 65)

    valores_media = []
    valores_mediana = []

    for region_a, region_b in combinations(
        colores_media.keys(), 2
    ):

        delta_media = calcular_delta_e(
            colores_media[region_a],
            colores_media[region_b]
        )

        delta_mediana = calcular_delta_e(
            colores_mediana[region_a],
            colores_mediana[region_b]
        )

        diferencia = delta_mediana - delta_media

        valores_media.append(delta_media)
        valores_mediana.append(delta_mediana)

        resultados.append({
            "imagen": nombre_imagen,
            "region_a": region_a,
            "region_b": region_b,
            "delta_e_media": round(
                delta_media, 4
            ),
            "delta_e_mediana": round(
                delta_mediana, 4
            ),
            "diferencia": round(
                diferencia, 4
            )
        })

        print(
            f"{region_a}-{region_b} | "
            f"Media={delta_media:.4f} | "
            f"Mediana={delta_mediana:.4f} | "
            f"Diferencia={diferencia:+.4f}"
        )

    promedio_media = np.mean(valores_media)
    promedio_mediana = np.mean(valores_mediana)

    print("\nRESUMEN")
    print(
        f"DeltaE promedio con media: "
        f"{promedio_media:.4f}"
    )
    print(
        f"DeltaE promedio con mediana: "
        f"{promedio_mediana:.4f}"
    )
    print(
        f"Diferencia entre metodos: "
        f"{promedio_mediana - promedio_media:+.4f}"
    )

# ==========================================
# 5. GUARDAR CSV
# ==========================================

columnas = [
    "imagen",
    "region_a",
    "region_b",
    "delta_e_media",
    "delta_e_mediana",
    "diferencia"
]

with open(
    ARCHIVO_SALIDA,
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    escritor = csv.DictWriter(
        archivo,
        fieldnames=columnas
    )

    escritor.writeheader()
    escritor.writerows(resultados)

print("\n" + "=" * 65)
print("COMPARACION FINALIZADA")
print("=" * 65)

print("Comparaciones realizadas:", len(resultados))
print("Archivo guardado en:")
print(ARCHIVO_SALIDA)

print(
    "\nNOTA: Esta prueba compara metodos "
    "estadisticos para representar regiones."
)

print(
    "No evalua todavia la mejora perceptual "
    "para protanopia o deuteranopia."
)
