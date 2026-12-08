
from pathlib import Path
from itertools import combinations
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

CARPETA_REGIONES = (
    BASE / "resultados_cromaticos"
    / "prueba_piloto"
    / "regiones_gt"
)

RUTA_REGIONES = (
    CARPETA_REGIONES / "00756_regiones_gt.csv"
)

CARPETA_SALIDA = (
    CARPETA_REGIONES / "redistribucion_controlada"
)

ALFA_MAX = 0.8
TAU = 0.25

# Matrices anteriores y variantes experimentales.
# Las variantes nuevas son hipotesis de redistribucion,
# no matrices validadas para personas con daltonismo.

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
        ],
        "controlada_positiva": [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ],
        "controlada_negativa": [
            [0.0, 0.0, 0.0],
            [-0.4, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ],
        "controlada_opuesta": [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [-0.4, 0.0, 0.0]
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
        ],
        "controlada_positiva": [
            [0.4, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ],
        "controlada_negativa": [
            [-0.4, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ],
        "controlada_opuesta": [
            [0.4, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, -0.4, 0.0]
        ]
    }
}

# ==========================================================
# 2. CARGA DE DATOS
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


def cargar_regiones(ruta):
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontro el CSV: {ruta}"
        )

    regiones = []

    with open(
        ruta,
        newline="",
        encoding="utf-8-sig"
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
# 3. CONVERSIONES Y SIMULACION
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


def simular(imagen, tipo, simulador):
    if tipo == "protanopia":
        deficiencia = simulate.Deficiency.PROTAN

    elif tipo == "deuteranopia":
        deficiencia = simulate.Deficiency.DEUTAN

    else:
        raise ValueError(
            f"Tipo desconocido: {tipo}"
        )

    return simulador.simulate_cvd(
        imagen,
        deficiencia,
        severity=1.0
    )


def corregir(imagen, tipo, matriz, simulador):
    original = imagen.astype(np.float64) / 255.0

    simulada = (
        simular(imagen, tipo, simulador)
        .astype(np.float64) / 255.0
    )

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

    # Recorte: al menos un canal fuera de [0, 1].
    fuera = np.any(
        (propuesta < 0.0) | (propuesta > 1.0),
        axis=2
    )

    recorte_pct = float(
        np.mean(fuera) * 100.0
    )

    corregida = np.clip(
        np.rint(
            lineal_a_srgb(propuesta) * 255.0
        ),
        0,
        255
    ).astype(np.uint8)

    return corregida, recorte_pct


# ==========================================================
# 4. MEDICION CROMATICA
# ==========================================================

def color_region(imagen, region, metodo):
    x = region["x"]
    y = region["y"]
    r = region["radio"]

    alto, ancho = imagen.shape[:2]

    if (
        x - r < 0
        or y - r < 0
        or x + r >= ancho
        or y + r >= alto
    ):
        raise ValueError(
            f"Region fuera de rango: {region['region']}"
        )

    pixeles = imagen[
        y - r:y + r + 1,
        x - r:x + r + 1
    ].reshape(-1, 3).astype(np.float64)

    if metodo == "media":
        return np.mean(pixeles, axis=0)

    if metodo == "mediana":
        return np.median(pixeles, axis=0)

    raise ValueError(
        f"Metodo desconocido: {metodo}"
    )


def calcular_delta_e(color_a, color_b):
    a = (
        np.asarray(color_a, dtype=np.float64)
        .reshape(1, 1, 3) / 255.0
    )

    b = (
        np.asarray(color_b, dtype=np.float64)
        .reshape(1, 1, 3) / 255.0
    )

    return float(
        deltaE_ciede2000(
            rgb2lab(a),
            rgb2lab(b)
        )[0, 0]
    )


def obtener_pares(imagen, regiones, metodo):
    colores = {
        region["region"]: color_region(
            imagen,
            region,
            metodo
        )
        for region in regiones
    }

    pares = {}

    for a, b in combinations(
        colores.keys(),
        2
    ):
        pares[(a, b)] = calcular_delta_e(
            colores[a],
            colores[b]
        )

    return pares


# ==========================================================
# 5. GUARDAR CSV
# ==========================================================

def guardar_csv(ruta, filas, columnas):
    with open(
        ruta,
        "w",
        newline="",
        encoding="utf-8"
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=columnas
        )

        escritor.writeheader()
        escritor.writerows(filas)


# ==========================================================
# 6. EVALUACION
# ==========================================================

def main():
    CARPETA_SALIDA.mkdir(
        parents=True,
        exist_ok=True
    )

    imagen = cargar_imagen(RUTA_IMAGEN)
    regiones = cargar_regiones(RUTA_REGIONES)

    simulador = simulate.Simulator_Machado2009()

    filas_resumen = []
    filas_pares = []

    print("=" * 72)
    print("EVALUACION DE REDISTRIBUCION CONTROLADA")
    print("=" * 72)

    print("Imagen: 00756.png")
    print(
        f"Resolucion: {imagen.shape[1]} x "
        f"{imagen.shape[0]}"
    )
    print("Regiones:", len(regiones))
    print("ALFA_MAX:", ALFA_MAX)
    print("TAU:", TAU)

    for tipo, matrices in MATRICES.items():

        print("\n" + "=" * 72)
        print(tipo.upper())
        print("=" * 72)

        simulada_antes = simular(
            imagen,
            tipo,
            simulador
        )

        for nombre, valores in matrices.items():

            matriz = np.asarray(
                valores,
                dtype=np.float64
            )

            corregida, recorte_pct = corregir(
                imagen,
                tipo,
                matriz,
                simulador
            )

            simulada_despues = simular(
                corregida,
                tipo,
                simulador
            )

            for metodo in ["media", "mediana"]:

                pares_antes = obtener_pares(
                    simulada_antes,
                    regiones,
                    metodo
                )

                pares_despues = obtener_pares(
                    simulada_despues,
                    regiones,
                    metodo
                )

                cambios = []
                aumentan = 0
                disminuyen = 0
                iguales = 0

                for par, valor_antes in pares_antes.items():

                    valor_despues = pares_despues[par]

                    cambio = (
                        valor_despues - valor_antes
                    )

                    cambios.append(cambio)

                    if cambio > 0.0001:
                        aumentan += 1

                    elif cambio < -0.0001:
                        disminuyen += 1

                    else:
                        iguales += 1

                    filas_pares.append({
                        "imagen": "00756.png",
                        "tipo": tipo,
                        "matriz": nombre,
                        "metodo": metodo,
                        "region_a": par[0],
                        "region_b": par[1],
                        "delta_e_antes": round(
                            valor_antes, 4
                        ),
                        "delta_e_despues": round(
                            valor_despues, 4
                        ),
                        "cambio": round(cambio, 4)
                    })

                promedio_antes = float(
                    np.mean(list(pares_antes.values()))
                )

                promedio_despues = float(
                    np.mean(list(pares_despues.values()))
                )

                cambio_promedio = (
                    promedio_despues - promedio_antes
                )

                filas_resumen.append({
                    "imagen": "00756.png",
                    "tipo": tipo,
                    "matriz": nombre,
                    "metodo": metodo,
                    "recorte_pct": round(
                        recorte_pct, 4
                    ),
                    "promedio_antes": round(
                        promedio_antes, 4
                    ),
                    "promedio_despues": round(
                        promedio_despues, 4
                    ),
                    "cambio_promedio": round(
                        cambio_promedio, 4
                    ),
                    "pares_aumentan": aumentan,
                    "pares_disminuyen": disminuyen,
                    "pares_iguales": iguales
                })

                print(
                    f"{nombre:25s} | "
                    f"{metodo:7s} | "
                    f"Recorte={recorte_pct:7.3f}% | "
                    f"Cambio={cambio_promedio:+8.4f} | "
                    f"+{aumentan:2d} "
                    f"-{disminuyen:2d} "
                    f"={iguales:2d}"
                )

    ruta_resumen = (
        CARPETA_SALIDA
        / "00756_redistribucion_resumen.csv"
    )

    ruta_pares = (
        CARPETA_SALIDA
        / "00756_redistribucion_pares.csv"
    )

    guardar_csv(
        ruta_resumen,
        filas_resumen,
        [
            "imagen",
            "tipo",
            "matriz",
            "metodo",
            "recorte_pct",
            "promedio_antes",
            "promedio_despues",
            "cambio_promedio",
            "pares_aumentan",
            "pares_disminuyen",
            "pares_iguales"
        ]
    )

    guardar_csv(
        ruta_pares,
        filas_pares,
        [
            "imagen",
            "tipo",
            "matriz",
            "metodo",
            "region_a",
            "region_b",
            "delta_e_antes",
            "delta_e_despues",
            "cambio"
        ]
    )

    print("\n" + "=" * 72)
    print("EVALUACION FINALIZADA")
    print("=" * 72)

    print(
        "Filas de resumen:",
        len(filas_resumen)
    )

    print(
        "Comparaciones por pares:",
        len(filas_pares)
    )

    print("\nArchivo resumen:")
    print(ruta_resumen)

    print("\nArchivo de pares:")
    print(ruta_pares)

    print(
        "\nNOTA: Estas metricas corresponden "
        "a simulaciones computacionales."
    )

    print(
        "No demuestran por si solas una mejora "
        "perceptual en personas con daltonismo."
    )


if __name__ == "__main__":
    main()
