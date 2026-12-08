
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

ARCHIVO_REGIONES = (
    CARPETA / "00756_regiones_candidatas.csv"
)

SALIDA = CARPETA / "pruebas_intensidad"
SALIDA.mkdir(parents=True, exist_ok=True)

# Intensidades que compararemos
INTENSIDADES = [0.0, 0.2, 0.4, 0.6, 0.8]

TAU = 0.25

MATRICES = {
    "protanopia": np.array([
        [0.0, 0.0, 0.0],
        [0.7, 1.0, 0.0],
        [0.7, 0.0, 1.0]
    ], dtype=np.float32),

    "deuteranopia": np.array([
        [1.0, 0.7, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.7, 1.0]
    ], dtype=np.float32)
}

TIPOS = {
    "protanopia": simulate.Deficiency.PROTAN,
    "deuteranopia": simulate.Deficiency.DEUTAN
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


def a_uint8(x):
    return np.round(
        np.clip(x, 0.0, 1.0) * 255.0
    ).astype(np.uint8)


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
                "nombre": fila["region"],
                "x": int(fila["x"]),
                "y": int(fila["y"]),
                "radio": int(fila["radio"])
            })

    return regiones


def colores_regiones(imagen, regiones):
    colores = {}

    alto, ancho = imagen.shape[:2]

    for region in regiones:
        nombre = region["nombre"]
        x = region["x"]
        y = region["y"]
        radio = region["radio"]

        if (
            x - radio < 0 or y - radio < 0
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


def delta_e(rgb_a, rgb_b):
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
    colores = colores_regiones(imagen, regiones)

    valores = []

    for region_a, region_b in combinations(
        colores.keys(), 2
    ):
        valores.append(
            delta_e(
                colores[region_a],
                colores[region_b]
            )
        )

    return float(np.mean(valores))


# ==========================================
# 3. PREPARACION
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

print("=" * 60)
print("PRUEBA DE INTENSIDAD CROMATICA")
print("=" * 60)
print("Imagen: 00756.png")
print("Intensidades:", INTENSIDADES)
print("TAU:", TAU)

# ==========================================
# 4. PRUEBAS
# ==========================================

for nombre, deficiencia in TIPOS.items():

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

    correccion = error @ MATRICES[nombre].T

    referencia_delta = promedio_delta_e(
        simulada_original,
        regiones
    )

    print("\n" + nombre.upper())
    print("-" * 60)
    print(f"Referencia sin correccion: {referencia_delta:.4f}")

    for alfa_max in INTENSIDADES:

        alfa = alfa_max * np.minimum(
            1.0,
            magnitud / TAU
        )

        propuesta = x + alfa * correccion

        porcentaje_recorte = np.mean(
            np.any(
                (propuesta < 0.0) | (propuesta > 1.0),
                axis=2
            )
        ) * 100.0

        corregida = a_uint8(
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

        valor_delta = promedio_delta_e(
            simulada_corregida,
            regiones
        )

        cambio = valor_delta - referencia_delta

        resultados.append({
            "tipo": nombre,
            "alfa_max": alfa_max,
            "tau": TAU,
            "delta_e_referencia": round(
                referencia_delta, 4
            ),
            "delta_e_corregida": round(
                valor_delta, 4
            ),
            "cambio_delta_e": round(
                cambio, 4
            ),
            "porcentaje_recorte": round(
                porcentaje_recorte, 4
            )
        })

        print(
            f"Alfa={alfa_max:.1f} | "
            f"DeltaE={valor_delta:.4f} | "
            f"Cambio={cambio:+.4f} | "
            f"Recorte={porcentaje_recorte:.2f}%"
        )

# ==========================================
# 5. GUARDAR CSV
# ==========================================

RUTA_CSV = SALIDA / "00756_pruebas_intensidad.csv"

with open(
    RUTA_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    columnas = [
        "tipo",
        "alfa_max",
        "tau",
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

print("\n" + "=" * 60)
print("PRUEBAS FINALIZADAS")
print("=" * 60)
print("Resultados guardados en:")
print(RUTA_CSV)

print(
    "\nNota: estos resultados son exploratorios "
    "y no representan validacion perceptual."
)
