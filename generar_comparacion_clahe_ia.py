
from pathlib import Path
import csv
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ==========================================
# 1. RUTAS DEL PROYECTO
# ==========================================

BASE = Path(__file__).resolve().parent

INPUT = BASE / "dataset_lol_v2" / "Test" / "Input"
GT = BASE / "dataset_lol_v2" / "Test" / "GT"

CLAHE = (
    BASE / "resultados_clahe"
    / "evaluacion_15"
    / "imagenes_mejoradas"
)

ZERO_DCE = (
    BASE / "resultados_ia"
    / "evaluacion_15"
    / "imagenes_mejoradas"
)

CSV_CLAHE = (
    BASE / "resultados_clahe"
    / "evaluacion_15"
    / "resultados_15_clahe.csv"
)

CSV_ZERO = (
    BASE / "resultados_ia"
    / "evaluacion_15"
    / "resultados_15_zero_dce.csv"
)

CSV_SELECCION = (
    BASE / "seleccion_dataset"
    / "seleccion_15_definitiva.csv"
)

SALIDA = (
    BASE / "resultados_comparacion"
    / "catalogo_clahe_vs_zero_dce"
)

SALIDA.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. CONFIGURACION DEL CATALOGO
# ==========================================

ANCHO_IMAGEN = 320
ALTO_IMAGEN = 210

MARGEN = 24
ESPACIO_COLUMNAS = 18
ALTO_FILA = 270
ALTO_ENCABEZADO = 95

COLUMNAS = [
    "Input original",
    "CLAHE",
    "Zero-DCE++",
    "GT (referencia)"
]

ANCHO_PAGINA = (
    2 * MARGEN
    + 4 * ANCHO_IMAGEN
    + 3 * ESPACIO_COLUMNAS
)

ALTO_PAGINA = (
    ALTO_ENCABEZADO
    + 5 * ALTO_FILA
    + MARGEN
)


def fuente(tamano, negrita=False):
    posibles = [
        "C:/Windows/Fonts/arialbd.ttf"
        if negrita
        else "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans-Bold.ttf"
        if negrita
        else "DejaVuSans.ttf"
    ]

    for ruta in posibles:
        try:
            return ImageFont.truetype(ruta, tamano)
        except OSError:
            continue

    return ImageFont.load_default()


FUENTE_TITULO = fuente(25, True)
FUENTE_SUBTITULO = fuente(17, True)
FUENTE_TEXTO = fuente(15)
FUENTE_DATOS = fuente(14)


def leer_csv(ruta):
    with ruta.open(
        "r", encoding="utf-8-sig", newline=""
    ) as archivo:
        return list(csv.DictReader(archivo))


def cargar_imagen(ruta):
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontro la imagen: {ruta}"
        )

    with Image.open(ruta) as imagen:
        return imagen.convert("RGB").copy()


def colocar_imagen(lamina, ruta, x, y):
    imagen = cargar_imagen(ruta)

    imagen.thumbnail(
        (ANCHO_IMAGEN, ALTO_IMAGEN),
        Image.Resampling.LANCZOS
    )

    fondo = Image.new(
        "RGB",
        (ANCHO_IMAGEN, ALTO_IMAGEN),
        (238, 241, 245)
    )

    pos_x = (ANCHO_IMAGEN - imagen.width) // 2
    pos_y = (ALTO_IMAGEN - imagen.height) // 2

    fondo.paste(imagen, (pos_x, pos_y))
    lamina.paste(fondo, (x, y))


def numero(valor):
    return float(valor)


def main():
    seleccion = leer_csv(CSV_SELECCION)
    datos_clahe = {
        fila["archivo"]: fila
        for fila in leer_csv(CSV_CLAHE)
    }
    datos_zero = {
        fila["archivo"]: fila
        for fila in leer_csv(CSV_ZERO)
    }

    if len(seleccion) != 15:
        raise ValueError(
            "El archivo de seleccion debe contener 15 imagenes."
        )

    nombres = [fila["archivo"] for fila in seleccion]

    if len(set(nombres)) != 15:
        raise ValueError(
            "Existen imagenes repetidas en la seleccion."
        )

    total_paginas = math.ceil(len(nombres) / 5)

    for pagina in range(total_paginas):
        lamina = Image.new(
            "RGB",
            (ANCHO_PAGINA, ALTO_PAGINA),
            "white"
        )

        dibujo = ImageDraw.Draw(lamina)

        titulo = (
            f"CLAHE vs Zero-DCE++ | "
            f"Pagina {pagina + 1}/{total_paginas}"
        )

        dibujo.text(
            (MARGEN, 18),
            titulo,
            font=FUENTE_TITULO,
            fill=(20, 36, 60)
        )

        for columna, encabezado in enumerate(COLUMNAS):
            x = (
                MARGEN
                + columna * (
                    ANCHO_IMAGEN + ESPACIO_COLUMNAS
                )
            )

            dibujo.text(
                (x, 65),
                encabezado,
                font=FUENTE_SUBTITULO,
                fill=(45, 45, 45)
            )

        inicio = pagina * 5
        fin = min(inicio + 5, len(nombres))

        for indice in range(inicio, fin):
            nombre = nombres[indice]
            posicion = indice - inicio

            if nombre not in datos_clahe:
                raise ValueError(
                    f"Faltan metricas CLAHE: {nombre}"
                )

            if nombre not in datos_zero:
                raise ValueError(
                    f"Faltan metricas Zero-DCE++: {nombre}"
                )

            y = ALTO_ENCABEZADO + posicion * ALTO_FILA

            rutas = [
                INPUT / nombre,
                CLAHE / nombre,
                ZERO_DCE / nombre,
                GT / nombre
            ]

            for columna, ruta in enumerate(rutas):
                x = (
                    MARGEN
                    + columna * (
                        ANCHO_IMAGEN + ESPACIO_COLUMNAS
                    )
                )

                colocar_imagen(lamina, ruta, x, y)

            clahe = datos_clahe[nombre]
            zero = datos_zero[nombre]

            texto_nombre = (
                f"{indice + 1:02d}. {nombre}"
            )

            dibujo.text(
                (MARGEN, y + ALTO_IMAGEN + 6),
                texto_nombre,
                font=FUENTE_SUBTITULO,
                fill=(20, 36, 60)
            )

            texto_clahe = (
                f"CLAHE: PSNR {numero(clahe['psnr_clahe']):.2f} dB"
                f" | SSIM {numero(clahe['ssim_clahe']):.3f}"
            )

            texto_zero = (
                f"Zero-DCE++: PSNR {numero(zero['psnr_ia']):.2f} dB"
                f" | SSIM {numero(zero['ssim_ia']):.3f}"
            )

            dibujo.text(
                (MARGEN + 200, y + ALTO_IMAGEN + 5),
                texto_clahe,
                font=FUENTE_DATOS,
                fill=(65, 65, 65)
            )

            dibujo.text(
                (MARGEN + 200, y + ALTO_IMAGEN + 27),
                texto_zero,
                font=FUENTE_DATOS,
                fill=(65, 65, 65)
            )

            dibujo.line(
                [
                    (MARGEN, y + ALTO_FILA - 5),
                    (
                        ANCHO_PAGINA - MARGEN,
                        y + ALTO_FILA - 5
                    )
                ],
                fill=(210, 215, 220),
                width=2
            )

        ruta_salida = (
            SALIDA
            / f"comparacion_clahe_zero_pagina_{pagina + 1}.jpg"
        )

        lamina.save(
            ruta_salida,
            quality=95,
            subsampling=0
        )

        print(f"Generado: {ruta_salida}")

    print("\nPROCESO FINALIZADO")
    print("Total de escenas comparadas:", len(nombres))
    print("Total de laminas:", total_paginas)


if __name__ == "__main__":
    main()
