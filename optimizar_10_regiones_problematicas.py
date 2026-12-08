
from pathlib import Path
import csv
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.color import rgb2lab, deltaE_ciede2000


# ============================================================
# 1. CONFIGURACION
# ============================================================

BASE = Path(__file__).resolve().parent

CARPETA_GT = BASE / "dataset_lol_v2" / "Test" / "GT"

CARPETA_CONSOLIDADA = (
    BASE / "resultados_cromaticos"
    / "regiones_15_consolidadas"
)

ARCHIVO_AUDITORIA = (
    CARPETA_CONSOLIDADA / "auditoria_90_regiones.csv"
)

CARPETA_SALIDA = (
    BASE / "resultados_cromaticos"
    / "optimizacion_10_regiones"
)

CARPETA_IMAGENES = CARPETA_SALIDA / "comparaciones"

CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)

RADIO = 3
TAMANO_PARCHE = 7

# Buscar dentro de 30 pixeles del punto original.
RADIO_BUSQUEDA = 30

# Distancia minima entre centros de regiones.
DISTANCIA_MINIMA = 15

# Umbrales exploratorios de la auditoria anterior.
UMBRAL_DESV_RGB = 18.0
UMBRAL_DELTAE_INTERNO = 10.0

# Limite para conservar aproximadamente el color original.
# Es una restriccion exploratoria, no clinica.
UMBRAL_CAMBIO_COLOR = 12.0

# Se evaluan primero los candidatos mas prometedores.
MAX_CANDIDATOS_DELTAE = 120

# Nunca reemplazar automaticamente coordenadas.
APLICAR_CAMBIOS = False


# ============================================================
# 2. FUNCIONES DE LECTURA
# ============================================================

def leer_csv(ruta):
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontro el archivo: {ruta}"
        )

    with open(ruta, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def guardar_csv(ruta, filas, columnas):
    with open(ruta, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columnas)
        writer.writeheader()
        writer.writerows(filas)


# ============================================================
# 3. FUNCIONES CROMATICAS
# ============================================================

def rgb_a_lab(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    rgb = np.clip(rgb / 255.0, 0, 1)

    return rgb2lab(
        rgb.reshape(1, 1, 3)
    )[0, 0]


def calcular_deltae_lab(lab1, lab2):
    resultado = deltaE_ciede2000(
        np.asarray(lab1).reshape(1, 1, 3),
        np.asarray(lab2).reshape(1, 1, 3)
    )
    return float(resultado[0, 0])


def calcular_deltae_rgb(rgb1, rgb2):
    return calcular_deltae_lab(
        rgb_a_lab(rgb1),
        rgb_a_lab(rgb2)
    )


def extraer_parche(imagen, x, y):
    alto, ancho = imagen.shape[:2]

    if not (
        RADIO <= x < ancho - RADIO
        and RADIO <= y < alto - RADIO
    ):
        raise ValueError(
            f"Parche fuera de limites: ({x}, {y})"
        )

    return imagen[
        y - RADIO:y + RADIO + 1,
        x - RADIO:x + RADIO + 1
    ]


def metricas_rapidas(parche):
    pixeles = parche.reshape(-1, 3).astype(np.float64)

    mediana = np.median(pixeles, axis=0)
    desviacion = float(np.std(pixeles, axis=0).mean())

    return mediana, desviacion


def metricas_completas(parche):
    pixeles = parche.reshape(-1, 3).astype(np.float64)

    mediana = np.median(pixeles, axis=0)
    desviacion = float(np.std(pixeles, axis=0).mean())

    # Mismo criterio de la auditoria original:
    # DeltaE00 promedio respecto a la mediana RGB.
    lab_mediana = rgb_a_lab(mediana)

    rgb_normalizado = np.clip(
        pixeles / 255.0, 0, 1
    ).reshape(-1, 1, 3)

    lab_pixeles = rgb2lab(rgb_normalizado)

    diferencias = deltaE_ciede2000(
        lab_pixeles,
        lab_mediana.reshape(1, 1, 3)
    )

    deltae_medio = float(np.mean(diferencias))

    return {
        "mediana_rgb": mediana,
        "desv_rgb": desviacion,
        "deltae_interno": deltae_medio,
        "cumple": (
            desviacion <= UMBRAL_DESV_RGB
            and deltae_medio <= UMBRAL_DELTAE_INTERNO
        ),
    }


# ============================================================
# 4. BUSQUEDA DE COORDENADAS ALTERNATIVAS
# ============================================================

def buscar_alternativa(
    imagen,
    x_original,
    y_original,
    otras_coordenadas
):
    alto, ancho = imagen.shape[:2]

    parche_original = extraer_parche(
        imagen, x_original, y_original
    )

    original = metricas_completas(parche_original)
    lab_original = rgb_a_lab(original["mediana_rgb"])

    candidatos = []

    x_min = max(RADIO, x_original - RADIO_BUSQUEDA)
    x_max = min(
        ancho - RADIO - 1,
        x_original + RADIO_BUSQUEDA
    )

    y_min = max(RADIO, y_original - RADIO_BUSQUEDA)
    y_max = min(
        alto - RADIO - 1,
        y_original + RADIO_BUSQUEDA
    )

    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):

            if x == x_original and y == y_original:
                continue

            distancia_origen = math.hypot(
                x - x_original,
                y - y_original
            )

            if distancia_origen > RADIO_BUSQUEDA:
                continue

            # Evitar solapamientos con otras regiones.
            demasiado_cerca = any(
                math.hypot(x - ox, y - oy)
                < DISTANCIA_MINIMA
                for ox, oy in otras_coordenadas
            )

            if demasiado_cerca:
                continue

            parche = extraer_parche(imagen, x, y)

            mediana, desviacion = metricas_rapidas(parche)

            cambio_color = calcular_deltae_lab(
                rgb_a_lab(mediana),
                lab_original
            )

            # No permitir cambios cromaticos grandes.
            if cambio_color > UMBRAL_CAMBIO_COLOR:
                continue

            # Primera seleccion basada en RGB.
            puntuacion = (
                desviacion
                + 0.15 * cambio_color
                + 0.02 * distancia_origen
            )

            candidatos.append({
                "x": x,
                "y": y,
                "puntuacion_rapida": puntuacion,
                "distancia_origen": distancia_origen,
                "cambio_color": cambio_color,
            })

    candidatos.sort(
        key=lambda c: c["puntuacion_rapida"]
    )

    # Evaluacion completa de los mejores candidatos.
    mejores = []

    for candidato in candidatos[:MAX_CANDIDATOS_DELTAE]:
        x = candidato["x"]
        y = candidato["y"]

        metricas = metricas_completas(
            extraer_parche(imagen, x, y)
        )

        # Priorizar cumplimiento de ambos umbrales.
        puntuacion_final = (
            metricas["desv_rgb"]
            + 1.5 * metricas["deltae_interno"]
            + 0.15 * candidato["cambio_color"]
            + 0.02 * candidato["distancia_origen"]
        )

        mejores.append({
            **candidato,
            **metricas,
            "puntuacion_final": puntuacion_final,
        })

    # Si hay candidatos que cumplen ambos umbrales,
    # seleccionamos entre ellos.
    aceptables = [
        c for c in mejores if c["cumple"]
    ]

    if aceptables:
        aceptables.sort(
            key=lambda c: c["puntuacion_final"]
        )
        elegido = aceptables[0]
        estado = "PROPUESTA_CUMPLE"

    elif mejores:
        mejores.sort(
            key=lambda c: c["puntuacion_final"]
        )
        elegido = mejores[0]
        estado = "PROPUESTA_NO_CUMPLE"

    else:
        elegido = None
        estado = "SIN_CANDIDATO"

    return original, elegido, estado, len(candidatos)


# ============================================================
# 5. VISUALIZACION
# ============================================================

def dibujar_comparacion(
    imagen_pil,
    region,
    original,
    propuesta,
    ruta_salida
):
    imagen = imagen_pil.convert("RGB").copy()
    draw = ImageDraw.Draw(imagen)

    try:
        fuente = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        fuente = ImageFont.load_default()

    x0, y0 = original

    # Rojo = coordenada original.
    draw.ellipse(
        (x0 - 7, y0 - 7, x0 + 7, y0 + 7),
        outline=(255, 30, 30),
        width=3
    )

    draw.rectangle(
        (
            x0 - RADIO,
            y0 - RADIO,
            x0 + RADIO,
            y0 + RADIO
        ),
        outline=(255, 30, 30),
        width=1
    )

    draw.text(
        (max(0, x0 - 8), max(0, y0 - 25)),
        f"{region} ORIGINAL",
        fill=(255, 255, 255),
        font=fuente,
        stroke_width=2,
        stroke_fill=(0, 0, 0)
    )

    if propuesta is not None:
        x1, y1 = propuesta

        # Verde = propuesta alternativa.
        draw.ellipse(
            (x1 - 7, y1 - 7, x1 + 7, y1 + 7),
            outline=(0, 255, 80),
            width=3
        )

        draw.rectangle(
            (
                x1 - RADIO,
                y1 - RADIO,
                x1 + RADIO,
                y1 + RADIO
            ),
            outline=(0, 255, 80),
            width=1
        )

        draw.line(
            (x0, y0, x1, y1),
            fill=(255, 230, 0),
            width=2
        )

        draw.text(
            (max(0, x1 - 8), min(imagen.height - 18, y1 + 12)),
            f"{region} PROPUESTA",
            fill=(255, 255, 255),
            font=fuente,
            stroke_width=2,
            stroke_fill=(0, 0, 0)
        )

    imagen.save(ruta_salida)


# ============================================================
# 6. PROCESAMIENTO PRINCIPAL
# ============================================================

def main():
    print("=" * 78)
    print("OPTIMIZACION EXPLORATORIA DE 10 REGIONES CROMATICAS")
    print("=" * 78)

    filas = leer_csv(ARCHIVO_AUDITORIA)

    regiones_problematicas = [
        fila for fila in filas
        if fila["estado"] == "REVISAR"
    ]

    print(f"Regiones en auditoria: {len(filas)}")
    print(
        "Regiones que requieren revision:",
        len(regiones_problematicas)
    )
    print()

    if len(filas) != 90:
        raise ValueError(
            "Se esperaban exactamente 90 regiones."
        )

    if len(regiones_problematicas) != 10:
        raise ValueError(
            "Se esperaban exactamente 10 regiones para revisar."
        )

    # Coordenadas de todas las regiones, agrupadas por imagen.
    coordenadas_por_imagen = {}

    for fila in filas:
        imagen = fila["imagen"]
        region = fila["region"]

        coordenadas_por_imagen.setdefault(imagen, {})

        coordenadas_por_imagen[imagen][region] = (
            int(fila["x"]),
            int(fila["y"])
        )

    resultados = []

    imagen_actual = None
    imagen_pil = None
    imagen_array = None

    for indice, fila in enumerate(
        regiones_problematicas, start=1
    ):
        archivo = fila["imagen"]
        region = fila["region"]

        x_original = int(fila["x"])
        y_original = int(fila["y"])

        if archivo != imagen_actual:
            ruta_gt = CARPETA_GT / archivo

            if not ruta_gt.exists():
                raise FileNotFoundError(
                    f"No se encontro: {ruta_gt}"
                )

            imagen_pil = Image.open(ruta_gt).convert("RGB")
            imagen_array = np.asarray(imagen_pil)
            imagen_actual = archivo

        otras_coordenadas = [
            coordenada
            for nombre, coordenada
            in coordenadas_por_imagen[archivo].items()
            if nombre != region
        ]

        original, propuesta, estado, total_candidatos = (
            buscar_alternativa(
                imagen_array,
                x_original,
                y_original,
                otras_coordenadas
            )
        )

        if propuesta is not None:
            x_nuevo = propuesta["x"]
            y_nuevo = propuesta["y"]

            desv_nueva = propuesta["desv_rgb"]
            deltae_nuevo = propuesta["deltae_interno"]

            cambio_color = propuesta["cambio_color"]
            distancia = propuesta["distancia_origen"]

            texto_nuevo = f"({x_nuevo},{y_nuevo})"
        else:
            x_nuevo = ""
            y_nuevo = ""
            desv_nueva = ""
            deltae_nuevo = ""
            cambio_color = ""
            distancia = ""
            texto_nuevo = "NINGUNA"

        resultado = {
            "imagen": archivo,
            "region": region,
            "x_original": x_original,
            "y_original": y_original,
            "x_propuesto": x_nuevo,
            "y_propuesto": y_nuevo,
            "desv_rgb_original": round(
                original["desv_rgb"], 4
            ),
            "desv_rgb_propuesta": (
                round(desv_nueva, 4)
                if propuesta is not None else ""
            ),
            "deltae_interno_original": round(
                original["deltae_interno"], 4
            ),
            "deltae_interno_propuesta": (
                round(deltae_nuevo, 4)
                if propuesta is not None else ""
            ),
            "cambio_color_deltae": (
                round(cambio_color, 4)
                if propuesta is not None else ""
            ),
            "distancia_pixeles": (
                round(distancia, 4)
                if propuesta is not None else ""
            ),
            "candidatos_encontrados": total_candidatos,
            "estado": estado,
            "validacion_visual": "PENDIENTE",
        }

        resultados.append(resultado)

        nombre_imagen = (
            f"{Path(archivo).stem}_{region}_comparacion.png"
        )

        ruta_comparacion = (
            CARPETA_IMAGENES / nombre_imagen
        )

        dibujar_comparacion(
            imagen_pil,
            region,
            (x_original, y_original),
            (
                (x_nuevo, y_nuevo)
                if propuesta is not None
                else None
            ),
            ruta_comparacion
        )

        print(
            f"{indice:02d}/10 | "
            f"{archivo} {region} | "
            f"Original=({x_original},{y_original}) | "
            f"Propuesta={texto_nuevo} | "
            f"{estado}"
        )

    # ========================================================
    # 7. GUARDAR RESULTADOS
    # ========================================================

    ruta_csv = (
        CARPETA_SALIDA
        / "propuestas_optimizacion_10.csv"
    )

    guardar_csv(
        ruta_csv,
        resultados,
        list(resultados[0].keys())
    )

    total_cumplen = sum(
        r["estado"] == "PROPUESTA_CUMPLE"
        for r in resultados
    )

    total_no_cumplen = sum(
        r["estado"] == "PROPUESTA_NO_CUMPLE"
        for r in resultados
    )

    total_sin_candidato = sum(
        r["estado"] == "SIN_CANDIDATO"
        for r in resultados
    )

    print()
    print("=" * 78)
    print("RESULTADOS DE LA BUSQUEDA")
    print("=" * 78)

    print(f"Regiones evaluadas: {len(resultados)}")
    print(f"Propuestas que cumplen: {total_cumplen}")
    print(f"Propuestas que no cumplen: {total_no_cumplen}")
    print(f"Sin candidato: {total_sin_candidato}")

    print()
    print("Archivo de propuestas:")
    print(ruta_csv)

    print()
    print("Imagenes comparativas:")
    print(CARPETA_IMAGENES)

    print()
    print("AVISO:")
    print("Las propuestas NO han sido aplicadas.")
    print("Todas requieren revision visual.")
    print("Los archivos originales permanecen intactos.")


if __name__ == "__main__":
    main()
