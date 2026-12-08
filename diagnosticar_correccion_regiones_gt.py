
from pathlib import Path
import csv

import numpy as np
from PIL import Image
from skimage.color import rgb2lab, deltaE_ciede2000
from daltonlens import simulate

# ==========================================================
# 1. CONFIGURACION
# ==========================================================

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
    / "regiones_gt"
)

ARCHIVO_REGIONES = CARPETA / "00756_regiones_gt.csv"

ARCHIVO_RESUMEN = (
    CARPETA / "00756_diagnostico_recorte.csv"
)

ARCHIVO_CAMBIOS = (
    CARPETA / "00756_diagnostico_cambios_regiones.csv"
)

ALFA_MAX = 0.8
TAU = 0.25

MATRICES = {
    "protanopia": {
        "original": np.array([
            [0.0, 0.0, 0.0],
            [0.7, 1.0, 0.0],
            [0.7, 0.0, 1.0]
        ], dtype=np.float64),

        "redistribucion_simple": np.array([
            [0.0, 0.0, 0.0],
            [0.7, 0.0, 0.0],
            [0.7, 0.0, 0.0]
        ], dtype=np.float64),

        "redistribucion_suave": np.array([
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.4, 0.0, 0.0]
        ], dtype=np.float64)
    },

    "deuteranopia": {
        "original": np.array([
            [1.0, 0.7, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.7, 1.0]
        ], dtype=np.float64),

        "redistribucion_simple": np.array([
            [0.0, 0.7, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.7, 0.0]
        ], dtype=np.float64),

        "redistribucion_suave": np.array([
            [0.0, 0.4, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.4, 0.0]
        ], dtype=np.float64)
    }
}

# ==========================================================
# 2. FUNCIONES DE CARGA
# ==========================================================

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


# ==========================================================
# 3. FUNCIONES DE COLOR
# ==========================================================

def srgb_a_lineal(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)

    return np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4
    )


def lineal_a_srgb(rgb):
    rgb = np.clip(rgb, 0.0, 1.0)

    return np.where(
        rgb <= 0.0031308,
        rgb * 12.92,
        1.055 * np.power(rgb, 1.0 / 2.4) - 0.055
    )


def simular_daltonismo(imagen, tipo, simulador):
    if tipo == "protanopia":
        deficiencia = simulate.Deficiency.PROTAN

    elif tipo == "deuteranopia":
        deficiencia = simulate.Deficiency.DEUTAN

    else:
        raise ValueError(
            f"Tipo no reconocido: {tipo}"
        )

    return simulador.simulate_cvd(
        imagen,
        deficiencia,
        severity=1.0
    )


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


def calcular_propuesta(imagen, tipo, matriz, simulador):
    original = imagen.astype(np.float64) / 255.0

    simulada = simular_daltonismo(
        imagen,
        tipo,
        simulador
    ).astype(np.float64) / 255.0

    x = srgb_a_lineal(original)
    xv = srgb_a_lineal(simulada)

    error = x - xv

    magnitud = np.linalg.norm(
        error,
        axis=2,
        keepdims=True
    )

    alfa = ALFA_MAX * np.minimum(
        1.0,
        magnitud / TAU
    )

    propuesta = x + alfa * (error @ matriz.T)

    return propuesta


def convertir_propuesta_a_imagen(propuesta):
    srgb = lineal_a_srgb(propuesta)

    return np.clip(
        np.rint(srgb * 255.0),
        0,
        255
    ).astype(np.uint8)


# ==========================================================
# 4. ANALISIS DE RECORTE
# ==========================================================

def analizar_recorte(propuesta):
    debajo = propuesta < 0.0
    encima = propuesta > 1.0

    fuera = debajo | encima

    pixeles_fuera = np.any(
        fuera,
        axis=2
    )

    porcentaje_pixeles = (
        np.mean(pixeles_fuera) * 100.0
    )

    porcentaje_canales = (
        np.mean(fuera, axis=(0, 1)) * 100.0
    )

    porcentaje_debajo = (
        np.mean(debajo, axis=(0, 1)) * 100.0
    )

    porcentaje_encima = (
        np.mean(encima, axis=(0, 1)) * 100.0
    )

    return {
        "pixeles_recortados_pct": round(
            float(porcentaje_pixeles), 4
        ),
        "canal_r_pct": round(
            float(porcentaje_canales[0]), 4
        ),
        "canal_g_pct": round(
            float(porcentaje_canales[1]), 4
        ),
        "canal_b_pct": round(
            float(porcentaje_canales[2]), 4
        ),
        "r_debajo_pct": round(
            float(porcentaje_debajo[0]), 4
        ),
        "g_debajo_pct": round(
            float(porcentaje_debajo[1]), 4
        ),
        "b_debajo_pct": round(
            float(porcentaje_debajo[2]), 4
        ),
        "r_encima_pct": round(
            float(porcentaje_encima[0]), 4
        ),
        "g_encima_pct": round(
            float(porcentaje_encima[1]), 4
        ),
        "b_encima_pct": round(
            float(porcentaje_encima[2]), 4
        )
    }


# ==========================================================
# 5. ANALISIS POR REGION
# ==========================================================

def analizar_region(
    imagen_antes,
    imagen_despues,
    region
):
    x = region["x"]
    y = region["y"]
    radio = region["radio"]

    alto, ancho = imagen_antes.shape[:2]

    if (
        x - radio < 0
        or y - radio < 0
        or x + radio >= ancho
        or y + radio >= alto
    ):
        raise ValueError(
            f"Region fuera de rango: {region['region']}"
        )

    antes = imagen_antes[
        y - radio:y + radio + 1,
        x - radio:x + radio + 1
    ].reshape(-1, 3).astype(np.float64)

    despues = imagen_despues[
        y - radio:y + radio + 1,
        x - radio:x + radio + 1
    ].reshape(-1, 3).astype(np.float64)

    media_antes = np.mean(antes, axis=0)
    media_despues = np.mean(despues, axis=0)

    mediana_antes = np.median(antes, axis=0)
    mediana_despues = np.median(despues, axis=0)

    diferencia_media = calcular_delta_e(
        media_antes,
        media_despues
    )

    diferencia_mediana = calcular_delta_e(
        mediana_antes,
        mediana_despues
    )

    # Comparacion de valores RGB enteros
    pixeles_cambiados = np.any(
        antes != despues,
        axis=1
    )

    porcentaje_cambiados = (
        np.mean(pixeles_cambiados) * 100.0
    )

    return {
        "delta_e_cambio_media": round(
            diferencia_media, 4
        ),
        "delta_e_cambio_mediana": round(
            diferencia_mediana, 4
        ),
        "pixeles_cambiados_pct": round(
            float(porcentaje_cambiados), 4
        ),
        "mediana_antes_r": int(mediana_antes[0]),
        "mediana_antes_g": int(mediana_antes[1]),
        "mediana_antes_b": int(mediana_antes[2]),
        "mediana_despues_r": int(mediana_despues[0]),
        "mediana_despues_g": int(mediana_despues[1]),
        "mediana_despues_b": int(mediana_despues[2])
    }


# ==========================================================
# 6. EJECUTAR DIAGNOSTICO
# ==========================================================

imagen = cargar_imagen(RUTA_IMAGEN)
regiones = cargar_regiones()

simulador = simulate.Simulator_Machado2009()

resumenes = []
cambios_regiones = []

print("=" * 70)
print("DIAGNOSTICO DE CORRECCION CROMATICA - REGIONES GT")
print("=" * 70)

print("Imagen: 00756.png")
print(
    f"Resolucion: {imagen.shape[1]} x "
    f"{imagen.shape[0]}"
)
print("Regiones:", len(regiones))
print("Alfa maximo:", ALFA_MAX)
print("Tau:", TAU)

for tipo in ["protanopia", "deuteranopia"]:

    print("\n" + "=" * 70)
    print(tipo.upper())
    print("=" * 70)

    simulada_antes = simular_daltonismo(
        imagen,
        tipo,
        simulador
    )

    for nombre_matriz, matriz in MATRICES[tipo].items():

        propuesta = calcular_propuesta(
            imagen,
            tipo,
            matriz,
            simulador
        )

        recorte = analizar_recorte(propuesta)

        corregida = convertir_propuesta_a_imagen(
            propuesta
        )

        simulada_despues = simular_daltonismo(
            corregida,
            tipo,
            simulador
        )

        resumenes.append({
            "imagen": "00756.png",
            "tipo": tipo,
            "matriz": nombre_matriz,
            **recorte
        })

        print(
            f"\nMatriz: {nombre_matriz}"
        )

        print(
            f"  Pixeles con recorte: "
            f"{recorte['pixeles_recortados_pct']:.4f}%"
        )

        print(
            f"  Canales afectados: "
            f"R={recorte['canal_r_pct']:.4f}% | "
            f"G={recorte['canal_g_pct']:.4f}% | "
            f"B={recorte['canal_b_pct']:.4f}%"
        )

        for region in regiones:

            datos = analizar_region(
                simulada_antes,
                simulada_despues,
                region
            )

            cambios_regiones.append({
                "imagen": "00756.png",
                "tipo": tipo,
                "matriz": nombre_matriz,
                "region": region["region"],
                **datos
            })

            print(
                f"  {region['region']} | "
                f"DeltaE media="
                f"{datos['delta_e_cambio_media']:.4f} | "
                f"DeltaE mediana="
                f"{datos['delta_e_cambio_mediana']:.4f} | "
                f"Pixeles cambiados="
                f"{datos['pixeles_cambiados_pct']:.2f}%"
            )

# ==========================================================
# 7. GUARDAR CSV
# ==========================================================

CARPETA.mkdir(
    parents=True,
    exist_ok=True
)

columnas_resumen = [
    "imagen",
    "tipo",
    "matriz",
    "pixeles_recortados_pct",
    "canal_r_pct",
    "canal_g_pct",
    "canal_b_pct",
    "r_debajo_pct",
    "g_debajo_pct",
    "b_debajo_pct",
    "r_encima_pct",
    "g_encima_pct",
    "b_encima_pct"
]

with open(
    ARCHIVO_RESUMEN,
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    escritor = csv.DictWriter(
        archivo,
        fieldnames=columnas_resumen
    )

    escritor.writeheader()
    escritor.writerows(resumenes)

columnas_cambios = [
    "imagen",
    "tipo",
    "matriz",
    "region",
    "delta_e_cambio_media",
    "delta_e_cambio_mediana",
    "pixeles_cambiados_pct",
    "mediana_antes_r",
    "mediana_antes_g",
    "mediana_antes_b",
    "mediana_despues_r",
    "mediana_despues_g",
    "mediana_despues_b"
]

with open(
    ARCHIVO_CAMBIOS,
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    escritor = csv.DictWriter(
        archivo,
        fieldnames=columnas_cambios
    )

    escritor.writeheader()
    escritor.writerows(cambios_regiones)

# ==========================================================
# 8. RESULTADO FINAL
# ==========================================================

print("\n" + "=" * 70)
print("DIAGNOSTICO FINALIZADO")
print("=" * 70)

print("Registros de recorte:", len(resumenes))
print("Registros por region:", len(cambios_regiones))

print("\nArchivo de recorte:")
print(ARCHIVO_RESUMEN)

print("\nArchivo de cambios:")
print(ARCHIVO_CAMBIOS)

print(
    "\nNOTA: El porcentaje de recorte se calcula "
    "antes de limitar los valores al rango [0, 1]."
)

print(
    "Los cambios por region se calculan sobre "
    "las imagenes simuladas antes y despues "
    "de la correccion."
)
