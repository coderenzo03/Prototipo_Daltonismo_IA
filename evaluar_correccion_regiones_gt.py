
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

ARCHIVO_PARES = (
    CARPETA / "00756_correccion_regiones_gt_pares.csv"
)

ARCHIVO_RESUMEN = (
    CARPETA / "00756_correccion_regiones_gt_resumen.csv"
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
            f"Tipo de daltonismo no valido: {tipo}"
        )

    return simulador.simulate_cvd(
        imagen,
        deficiencia,
        severity=1.0
    )


def aplicar_correccion(imagen, tipo, matriz, simulador):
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

    propuesta = x + alfa * (
        error @ matriz.T
    )

    corregida = lineal_a_srgb(propuesta)

    return np.clip(
        np.rint(corregida * 255.0),
        0,
        255
    ).astype(np.uint8)


def obtener_colores(imagen, regiones, metodo):
    colores = {}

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

        if metodo == "media":
            color = np.mean(
                pixeles,
                axis=0
            )

        elif metodo == "mediana":
            color = np.median(
                pixeles,
                axis=0
            )

        else:
            raise ValueError(
                f"Metodo desconocido: {metodo}"
            )

        colores[nombre] = color

    return colores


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


# ==========================================================
# 4. CARGAR IMAGEN Y REGIONES
# ==========================================================

imagen = cargar_imagen(RUTA_MEJORADA)
regiones = cargar_regiones()

simulador = simulate.Simulator_Machado2009()

resultados = []
resumenes = []

print("=" * 70)
print("EVALUACION DE CORRECCION CON REGIONES GT")
print("=" * 70)

print("Imagen: 00756.png")
print(
    f"Resolucion: {imagen.shape[1]} x "
    f"{imagen.shape[0]}"
)
print("Regiones:", len(regiones))
print("Metodos: media y mediana RGB")
print("Simulador: Machado 2009")
print("Alfa maximo:", ALFA_MAX)
print("Tau:", TAU)

# ==========================================================
# 5. EVALUACION POR TIPO DE DALTONISMO
# ==========================================================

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

        corregida = aplicar_correccion(
            imagen,
            tipo,
            matriz,
            simulador
        )

        simulada_despues = simular_daltonismo(
            corregida,
            tipo,
            simulador
        )

        print(
            f"\nMatriz: {nombre_matriz}"
        )

        for metodo in ["media", "mediana"]:

            colores_antes = obtener_colores(
                simulada_antes,
                regiones,
                metodo
            )

            colores_despues = obtener_colores(
                simulada_despues,
                regiones,
                metodo
            )

            cambios = []
            valores_antes = []
            valores_despues = []

            aumentan = 0
            disminuyen = 0
            iguales = 0

            for region_a, region_b in combinations(
                colores_antes.keys(),
                2
            ):

                delta_antes = calcular_delta_e(
                    colores_antes[region_a],
                    colores_antes[region_b]
                )

                delta_despues = calcular_delta_e(
                    colores_despues[region_a],
                    colores_despues[region_b]
                )

                cambio = (
                    delta_despues - delta_antes
                )

                cambios.append(cambio)
                valores_antes.append(delta_antes)
                valores_despues.append(delta_despues)

                # Tolerancia numerica para clasificar
                # cambios muy cercanos a cero.
                if cambio > 0.0001:
                    aumentan += 1

                elif cambio < -0.0001:
                    disminuyen += 1

                else:
                    iguales += 1

                resultados.append({
                    "imagen": "00756.png",
                    "tipo": tipo,
                    "matriz": nombre_matriz,
                    "metodo": metodo,
                    "region_a": region_a,
                    "region_b": region_b,
                    "delta_e_antes": round(
                        delta_antes, 4
                    ),
                    "delta_e_despues": round(
                        delta_despues, 4
                    ),
                    "cambio": round(
                        cambio, 4
                    )
                })

            promedio_antes = float(
                np.mean(valores_antes)
            )

            promedio_despues = float(
                np.mean(valores_despues)
            )

            cambio_promedio = (
                promedio_despues - promedio_antes
            )

            resumenes.append({
                "imagen": "00756.png",
                "tipo": tipo,
                "matriz": nombre_matriz,
                "metodo": metodo,
                "pares": len(cambios),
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
                f"  {metodo.upper()} | "
                f"Antes={promedio_antes:.4f} | "
                f"Despues={promedio_despues:.4f} | "
                f"Cambio={cambio_promedio:+.4f} | "
                f"Aumentan={aumentan} | "
                f"Disminuyen={disminuyen} | "
                f"Iguales={iguales}"
            )

# ==========================================================
# 6. GUARDAR RESULTADOS
# ==========================================================

CARPETA.mkdir(
    parents=True,
    exist_ok=True
)

columnas_pares = [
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

with open(
    ARCHIVO_PARES,
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    escritor = csv.DictWriter(
        archivo,
        fieldnames=columnas_pares
    )

    escritor.writeheader()
    escritor.writerows(resultados)

columnas_resumen = [
    "imagen",
    "tipo",
    "matriz",
    "metodo",
    "pares",
    "promedio_antes",
    "promedio_despues",
    "cambio_promedio",
    "pares_aumentan",
    "pares_disminuyen",
    "pares_iguales"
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

# ==========================================================
# 7. RESULTADO FINAL
# ==========================================================

print("\n" + "=" * 70)
print("EVALUACION FINALIZADA")
print("=" * 70)

print(
    "Comparaciones por pares:",
    len(resultados)
)

print(
    "Filas de resumen:",
    len(resumenes)
)

print("\nArchivo de pares:")
print(ARCHIVO_PARES)

print("\nArchivo de resumen:")
print(ARCHIVO_RESUMEN)

print(
    "\nIMPORTANTE: Los resultados corresponden "
    "a diferencias cromaticas en imagenes "
    "simuladas computacionalmente."
)

print(
    "No constituyen evidencia directa de "
    "mejora perceptual en personas con "
    "daltonismo."
)
