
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

ARCHIVO_REGIONES = (
    CARPETA / "00756_regiones_gt.csv"
)

ARCHIVO_SALIDA = (
    CARPETA / "00756_uniformidad_regiones.csv"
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
                "radio": int(fila["radio"]),
                "color_aparente": fila["color_aparente"]
            })

    if len(regiones) != 6:
        raise ValueError(
            "Se esperaban exactamente 6 regiones."
        )

    return regiones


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
    ].astype(np.float64)

    pixeles = recorte.reshape(-1, 3)

    # Promedio de los canales RGB
    rgb_promedio = np.mean(
        pixeles,
        axis=0
    )

    # Desviacion estandar de cada canal
    rgb_std = np.std(
        pixeles,
        axis=0
    )

    # Desviacion RGB promedio
    std_promedio = float(
        np.mean(rgb_std)
    )

    # Diferencia perceptual de cada pixel
    # respecto al color promedio de la region
    lab_pixeles = rgb2lab(
        recorte / 255.0
    )

    color_promedio = (
        rgb_promedio.reshape(1, 1, 3)
        / 255.0
    )

    lab_promedio = rgb2lab(
        color_promedio
    )

    diferencias = deltaE_ciede2000(
        lab_pixeles,
        lab_promedio
    )

    delta_e_promedio = float(
        np.mean(diferencias)
    )

    delta_e_maximo = float(
        np.max(diferencias)
    )

    return {
        "rgb_r": round(rgb_promedio[0], 2),
        "rgb_g": round(rgb_promedio[1], 2),
        "rgb_b": round(rgb_promedio[2], 2),
        "std_r": round(rgb_std[0], 2),
        "std_g": round(rgb_std[1], 2),
        "std_b": round(rgb_std[2], 2),
        "std_promedio": round(std_promedio, 4),
        "delta_e_promedio": round(
            delta_e_promedio, 4
        ),
        "delta_e_maximo": round(
            delta_e_maximo, 4
        )
    }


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

gt = gt[
    :alto_comun,
    :ancho_comun
]

mejorada = mejorada[
    :alto_comun,
    :ancho_comun
]

imagenes = {
    "GT": gt,
    "Zero-DCE++": mejorada
}

resultados = []

print("=" * 65)
print("VALIDACION DE UNIFORMIDAD CROMATICA")
print("=" * 65)

print("Imagen: 00756.png")
print(
    f"Zona comun: "
    f"{ancho_comun} x {alto_comun}"
)

print("Regiones evaluadas:", len(regiones))

# ==========================================
# 4. EVALUACION
# ==========================================

for nombre_imagen, imagen in imagenes.items():

    print("\n" + "=" * 65)
    print(nombre_imagen)
    print("=" * 65)

    for region in regiones:

        datos = analizar_region(
            imagen,
            region
        )

        fila = {
            "imagen": nombre_imagen,
            "region": region["region"],
            "x": region["x"],
            "y": region["y"],
            "radio": region["radio"],
            "color_aparente": region["color_aparente"],
            **datos
        }

        resultados.append(fila)

        print(
            f"{region['region']} | "
            f"RGB=({datos['rgb_r']:.2f}, "
            f"{datos['rgb_g']:.2f}, "
            f"{datos['rgb_b']:.2f}) | "
            f"STD={datos['std_promedio']:.4f} | "
            f"DeltaE promedio={datos['delta_e_promedio']:.4f} | "
            f"DeltaE maximo={datos['delta_e_maximo']:.4f}"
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
    "color_aparente",
    "rgb_r",
    "rgb_g",
    "rgb_b",
    "std_r",
    "std_g",
    "std_b",
    "std_promedio",
    "delta_e_promedio",
    "delta_e_maximo"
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
print("EVALUACION FINALIZADA")
print("=" * 65)

print("Registros generados:", len(resultados))
print("Archivo guardado en:")
print(ARCHIVO_SALIDA)

print(
    "\nNOTA: Una menor variabilidad indica "
    "mayor uniformidad dentro de la region."
)

print(
    "No se aplica un umbral de aprobacion "
    "sin analizar primero los resultados."
)
