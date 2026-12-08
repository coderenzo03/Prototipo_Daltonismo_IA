
from pathlib import Path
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

ARCHIVO_REGIONES = CARPETA / "00756_regiones_gt.csv"

ARCHIVO_SALIDA = (
    CARPETA / "00756_robustez_regiones.csv"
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


def calcular_delta_e(rgb_a, rgb_b):
    a = np.asarray(
        rgb_a, dtype=np.float64
    ).reshape(1, 1, 3) / 255.0

    b = np.asarray(
        rgb_b, dtype=np.float64
    ).reshape(1, 1, 3) / 255.0

    return float(
        deltaE_ciede2000(
            rgb2lab(a),
            rgb2lab(b)
        )[0, 0]
    )


def analizar_region(imagen, region):
    x = region["x"]
    y = region["y"]
    radio = region["radio"]

    alto, ancho = imagen.shape[:2]

    if (
        x - radio < 0
        or y - radio < 0
        or x + radio >= ancho
        or y + radio >= alto
    ):
        raise ValueError(
            f"Region fuera de rango: {region['region']}"
        )

    recorte = imagen[
        y - radio:y + radio + 1,
        x - radio:x + radio + 1
    ]

    pixeles = recorte.reshape(-1, 3).astype(
        np.float64
    )

    media = np.mean(pixeles, axis=0)
    mediana = np.median(pixeles, axis=0)

    # Diferencia entre los dos colores representativos
    diferencia_media_mediana = calcular_delta_e(
        media,
        mediana
    )

    # Distancia cromatica de cada pixel
    # respecto a la mediana RGB
    lab_pixeles = rgb2lab(
        pixeles.reshape(-1, 1, 3) / 255.0
    )

    lab_mediana = rgb2lab(
        mediana.reshape(1, 1, 3) / 255.0
    )

    diferencias = deltaE_ciede2000(
        lab_pixeles,
        lab_mediana
    ).reshape(-1)

    # Resumen descriptivo de las distancias
    p50 = float(np.percentile(diferencias, 50))
    p90 = float(np.percentile(diferencias, 90))
    maximo = float(np.max(diferencias))

    # Comparacion de dispersion de cada canal
    desviacion = np.std(pixeles, axis=0)

    return {
        "media_r": round(media[0], 2),
        "media_g": round(media[1], 2),
        "media_b": round(media[2], 2),
        "mediana_r": round(mediana[0], 2),
        "mediana_g": round(mediana[1], 2),
        "mediana_b": round(mediana[2], 2),
        "delta_e_media_mediana": round(
            diferencia_media_mediana, 4
        ),
        "delta_e_p50": round(p50, 4),
        "delta_e_p90": round(p90, 4),
        "delta_e_maximo": round(maximo, 4),
        "std_promedio": round(
            float(np.mean(desviacion)), 4
        )
    }


# ==========================================
# 3. CARGAR DATOS
# ==========================================

gt = cargar_imagen(RUTA_GT)
mejorada = cargar_imagen(RUTA_MEJORADA)

regiones = cargar_regiones()

alto_comun = min(gt.shape[0], mejorada.shape[0])
ancho_comun = min(gt.shape[1], mejorada.shape[1])

gt = gt[:alto_comun, :ancho_comun]
mejorada = mejorada[:alto_comun, :ancho_comun]

imagenes = {
    "GT": gt,
    "Zero-DCE++": mejorada
}

resultados = []

print("=" * 65)
print("ANALISIS DE ROBUSTEZ DE REGIONES CROMATICAS")
print("=" * 65)

print("Imagen: 00756.png")
print(f"Zona comun: {ancho_comun} x {alto_comun}")
print("Regiones evaluadas:", len(regiones))

# ==========================================
# 4. EVALUACION
# ==========================================

for nombre_imagen, imagen in imagenes.items():

    print("\n" + "=" * 65)
    print(nombre_imagen)
    print("=" * 65)

    for region in regiones:

        datos = analizar_region(imagen, region)

        resultados.append({
            "imagen": nombre_imagen,
            "region": region["region"],
            "x": region["x"],
            "y": region["y"],
            "radio": region["radio"],
            **datos
        })

        print(
            f"{region['region']} | "
            f"Media=({datos['media_r']:.2f}, "
            f"{datos['media_g']:.2f}, "
            f"{datos['media_b']:.2f}) | "
            f"Mediana=({datos['mediana_r']:.2f}, "
            f"{datos['mediana_g']:.2f}, "
            f"{datos['mediana_b']:.2f})"
        )

        print(
            f"    DeltaE media-mediana: "
            f"{datos['delta_e_media_mediana']:.4f} | "
            f"P50: {datos['delta_e_p50']:.4f} | "
            f"P90: {datos['delta_e_p90']:.4f} | "
            f"Maximo: {datos['delta_e_maximo']:.4f}"
        )

# ==========================================
# 5. GUARDAR CSV
# ==========================================

columnas = [
    "imagen",
    "region",
    "x",
    "y",
    "radio",
    "media_r",
    "media_g",
    "media_b",
    "mediana_r",
    "mediana_g",
    "mediana_b",
    "delta_e_media_mediana",
    "delta_e_p50",
    "delta_e_p90",
    "delta_e_maximo",
    "std_promedio"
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
print("ANALISIS FINALIZADO")
print("=" * 65)

print("Registros generados:", len(resultados))
print("Archivo guardado en:")
print(ARCHIVO_SALIDA)

print(
    "\nNOTA: La mediana reduce la influencia "
    "de valores extremos, pero no elimina "
    "el ruido ni garantiza uniformidad."
)
