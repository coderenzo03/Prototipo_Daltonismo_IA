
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

CARPETA_MATRICES = (
    CARPETA / "comparacion_matrices"
)

ARCHIVO_REGIONES = (
    CARPETA / "00756_regiones_candidatas.csv"
)

TIPOS = ["protanopia", "deuteranopia"]

MATRICES = [
    "original",
    "redistribucion_simple",
    "redistribucion_suave"
]

ARCHIVO_SALIDA = (
    CARPETA_MATRICES
    / "00756_analisis_pares_matrices.csv"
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
                "nombre": fila["region"],
                "x": int(fila["x"]),
                "y": int(fila["y"]),
                "radio": int(fila["radio"])
            })

    if len(regiones) != 6:
        raise ValueError(
            "Se esperaban 6 regiones."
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


def calcular_pares(imagen, regiones):
    colores = obtener_colores(imagen, regiones)
    pares = {}

    for region_a, region_b in combinations(
        colores.keys(), 2
    ):
        clave = (region_a, region_b)

        pares[clave] = calcular_delta_e(
            colores[region_a],
            colores[region_b]
        )

    return pares


# ==========================================
# 3. EJECUCION
# ==========================================

regiones = cargar_regiones()
resultados = []

print("=" * 65)
print("ANALISIS DE PARES CROMATICOS POR MATRIZ")
print("=" * 65)
print("Imagen: 00756.png")
print("Regiones:", len(regiones))

for tipo in TIPOS:

    ruta_referencia = (
        CARPETA
        / f"00756_sin_correccion_{tipo}.png"
    )

    imagen_referencia = cargar_imagen(
        ruta_referencia
    )

    pares_referencia = calcular_pares(
        imagen_referencia,
        regiones
    )

    print("\n" + "=" * 65)
    print(tipo.upper())
    print("=" * 65)

    for matriz in MATRICES:

        ruta_corregida = (
            CARPETA_MATRICES
            / f"00756_{tipo}_{matriz}_simulada.png"
        )

        imagen_corregida = cargar_imagen(
            ruta_corregida
        )

        if imagen_corregida.shape != imagen_referencia.shape:
            raise ValueError(
                f"Dimensiones diferentes: {tipo}, {matriz}"
            )

        pares_corregidos = calcular_pares(
            imagen_corregida,
            regiones
        )

        aumentos = 0
        disminuciones = 0
        iguales = 0

        print("\nMATRIZ:", matriz)
        print("-" * 65)

        for par, valor_antes in pares_referencia.items():

            valor_despues = pares_corregidos[par]
            cambio = valor_despues - valor_antes

            if cambio > 0.0001:
                estado = "AUMENTO"
                aumentos += 1
            elif cambio < -0.0001:
                estado = "DISMINUCION"
                disminuciones += 1
            else:
                estado = "SIN_CAMBIO"
                iguales += 1

            resultados.append({
                "tipo": tipo,
                "matriz": matriz,
                "region_a": par[0],
                "region_b": par[1],
                "delta_e_antes": round(
                    valor_antes, 4
                ),
                "delta_e_despues": round(
                    valor_despues, 4
                ),
                "cambio_delta_e": round(
                    cambio, 4
                ),
                "estado": estado
            })

            print(
                f"{par[0]}-{par[1]} | "
                f"{valor_antes:.4f} -> "
                f"{valor_despues:.4f} | "
                f"{cambio:+.4f} | "
                f"{estado}"
            )

        print("\nRESUMEN DE LA MATRIZ")
        print("Pares con aumento:", aumentos)
        print("Pares con disminucion:", disminuciones)
        print("Pares sin cambio:", iguales)

# ==========================================
# 4. GUARDAR RESULTADOS
# ==========================================

columnas = [
    "tipo",
    "matriz",
    "region_a",
    "region_b",
    "delta_e_antes",
    "delta_e_despues",
    "cambio_delta_e",
    "estado"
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

print("Comparaciones realizadas:", len(resultados))
print("Archivo guardado en:")
print(ARCHIVO_SALIDA)

print(
    "\nNOTA: Los cambios de Delta E00 son resultados "
    "de una simulacion, no pruebas de percepcion humana."
)
