
from pathlib import Path
from itertools import combinations
import csv

import numpy as np
from PIL import Image
from daltonlens import simulate
from skimage.color import rgb2lab, deltaE_ciede2000

# ==========================================
# 1. CONFIGURACION
# ==========================================

BASE = Path(__file__).resolve().parent

ENTRADA = (
    BASE / "resultados_ia"
    / "evaluacion_15"
    / "imagenes_mejoradas"
    / "00756.png"
)

CARPETA = (
    BASE / "resultados_cromaticos"
    / "prueba_piloto"
)

REGIONES_CSV = (
    CARPETA / "00756_regiones_candidatas.csv"
)

SALIDA = CARPETA / "comparacion_matrices"
SALIDA.mkdir(parents=True, exist_ok=True)

ALFA_MAX = 0.8
TAU = 0.25

TIPOS = {
    "protanopia": simulate.Deficiency.PROTAN,
    "deuteranopia": simulate.Deficiency.DEUTAN
}

# Cada matriz es una alternativa experimental.
# No se consideran matrices clinicamente validadas.

MATRICES = {
    "protanopia": {
        "original": [
            [0.0, 0.0, 0.0],
            [0.7, 1.0, 0.0],
            [0.7, 0.0, 1.0]
        ],
        "redistribucion_simple": [
            [0.0, 0.0, 0.0],
            [0.7, 0.0, 0.0],
            [0.7, 0.0, 0.0]
        ],
        "redistribucion_suave": [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.4, 0.0, 0.0]
        ]
    },

    "deuteranopia": {
        "original": [
            [1.0, 0.7, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.7, 1.0]
        ],
        "redistribucion_simple": [
            [0.0, 0.7, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.7, 0.0]
        ],
        "redistribucion_suave": [
            [0.0, 0.4, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.4, 0.0]
        ]
    }
}

# ==========================================
# 2. FUNCIONES
# ==========================================

def srgb_a_lineal(x):
    x = np.clip(x, 0.0, 1.0)

    return np.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4
    )


def lineal_a_srgb(x):
    x = np.clip(x, 0.0, 1.0)

    return np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(x, 1.0 / 2.4) - 0.055
    )


def convertir_uint8(x):
    return np.round(
        np.clip(x, 0.0, 1.0) * 255.0
    ).astype(np.uint8)


def cargar_regiones():
    regiones = []

    with open(
        REGIONES_CSV,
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

    return regiones


def obtener_colores(imagen, regiones):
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
                f"Region fuera de imagen: {nombre}"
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


def promedio_delta_e(imagen, regiones):
    colores = obtener_colores(imagen, regiones)
    diferencias = []

    for a, b in combinations(colores.keys(), 2):
        diferencias.append(
            calcular_delta_e(
                colores[a],
                colores[b]
            )
        )

    return float(np.mean(diferencias))


# ==========================================
# 3. CARGAR IMAGEN
# ==========================================

if not ENTRADA.is_file():
    raise FileNotFoundError(
        f"No se encontro la imagen: {ENTRADA}"
    )

imagen = np.asarray(
    Image.open(ENTRADA).convert("RGB"),
    dtype=np.uint8
)

regiones = cargar_regiones()

simulador = simulate.Simulator_Machado2009()

x = srgb_a_lineal(
    imagen.astype(np.float32) / 255.0
)

resultados = []

print("=" * 65)
print("COMPARACION DE MATRICES CROMATICAS")
print("=" * 65)
print("Imagen: 00756.png")
print("ALFA_MAX:", ALFA_MAX)
print("TAU:", TAU)

# ==========================================
# 4. EVALUAR MATRICES
# ==========================================

for tipo, deficiencia in TIPOS.items():

    simulada_original = np.asarray(
        simulador.simulate_cvd(
            imagen,
            deficiencia,
            severity=1.0
        ),
        dtype=np.uint8
    )

    xv = srgb_a_lineal(
        simulada_original.astype(np.float32) / 255.0
    )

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

    referencia = promedio_delta_e(
        simulada_original,
        regiones
    )

    print("\n" + tipo.upper())
    print("-" * 65)

    print(
        f"DeltaE sin correccion: {referencia:.4f}"
    )

    for nombre_matriz, valores in MATRICES[tipo].items():

        matriz = np.asarray(
            valores,
            dtype=np.float32
        )

        correccion = error @ matriz.T

        propuesta = x + alfa * correccion

        recorte = np.mean(
            np.any(
                (propuesta < 0.0)
                | (propuesta > 1.0),
                axis=2
            )
        ) * 100.0

        corregida = convertir_uint8(
            lineal_a_srgb(propuesta)
        )

        simulada_corregida = np.asarray(
            simulador.simulate_cvd(
                corregida,
                deficiencia,
                severity=1.0
            ),
            dtype=np.uint8
        )

        delta_corregida = promedio_delta_e(
            simulada_corregida,
            regiones
        )

        cambio = delta_corregida - referencia

        # Guardar imagen corregida sin simulacion
        Image.fromarray(corregida).save(
            SALIDA / f"00756_{tipo}_{nombre_matriz}.png"
        )

        # Guardar imagen simulada para comparacion
        Image.fromarray(simulada_corregida).save(
            SALIDA / (
                f"00756_{tipo}_{nombre_matriz}_simulada.png"
            )
        )

        resultados.append({
            "tipo": tipo,
            "matriz": nombre_matriz,
            "delta_e_referencia": round(
                referencia, 4
            ),
            "delta_e_corregida": round(
                delta_corregida, 4
            ),
            "cambio_delta_e": round(
                cambio, 4
            ),
            "porcentaje_recorte": round(
                recorte, 4
            )
        })

        print(
            f"{nombre_matriz:24s} | "
            f"DeltaE={delta_corregida:.4f} | "
            f"Cambio={cambio:+.4f} | "
            f"Recorte={recorte:.2f}%"
        )

# ==========================================
# 5. GUARDAR RESULTADOS
# ==========================================

ARCHIVO_SALIDA = (
    SALIDA / "00756_comparacion_matrices.csv"
)

with open(
    ARCHIVO_SALIDA,
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    columnas = [
        "tipo",
        "matriz",
        "delta_e_referencia",
        "delta_e_corregida",
        "cambio_delta_e",
        "porcentaje_recorte"
    ]

    escritor = csv.DictWriter(
        archivo,
        fieldnames=columnas
    )

    escritor.writeheader()
    escritor.writerows(resultados)

print("\n" + "=" * 65)
print("COMPARACION FINALIZADA")
print("=" * 65)

print("Resultados guardados en:")
print(ARCHIVO_SALIDA)

print(
    "\nNota: estas matrices son experimentales. "
    "Los resultados no demuestran mejoras perceptuales."
)
