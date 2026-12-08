
from pathlib import Path
import csv
import time

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

BASE = Path(__file__).resolve().parent

INPUT = BASE / "dataset_lol_v2" / "Test" / "Input"
GT = BASE / "dataset_lol_v2" / "Test" / "GT"

SELECCION = (
    BASE / "seleccion_dataset" / "seleccion_15_definitiva.csv"
)

SALIDA = BASE / "resultados_clahe" / "evaluacion_15"
IMAGENES = SALIDA / "imagenes_mejoradas"

IMAGENES.mkdir(parents=True, exist_ok=True)

# Configuracion inicial de CLAHE
CLIP_LIMIT = 2.0
TILE_GRID_SIZE = (8, 8)

# Mantener la misma region utilizada en Zero-DCE++
FACTOR_RECORTE = 12


def cargar_rgb(ruta):
    with Image.open(ruta) as imagen:
        return np.asarray(imagen.convert("RGB"))


def aplicar_clahe(imagen_rgb):
    # CLAHE sobre luminancia para reducir alteraciones
    # directas en los canales cromaticos.
    lab = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=CLIP_LIMIT,
        tileGridSize=TILE_GRID_SIZE
    )

    l_mejorada = clahe.apply(l)

    lab_mejorada = cv2.merge(
        (l_mejorada, a, b)
    )

    return cv2.cvtColor(
        lab_mejorada,
        cv2.COLOR_LAB2RGB
    )


def evaluar(imagen, referencia):
    psnr = peak_signal_noise_ratio(
        referencia,
        imagen,
        data_range=255
    )

    ssim = structural_similarity(
        referencia,
        imagen,
        channel_axis=2,
        data_range=255
    )

    return float(psnr), float(ssim)


def main():
    print("=" * 60)
    print("EVALUACION DE 15 IMAGENES CON CLAHE")
    print("=" * 60)

    with SELECCION.open(
        "r", encoding="utf-8-sig", newline=""
    ) as archivo:
        seleccion = list(csv.DictReader(archivo))

    if len(seleccion) != 15:
        raise ValueError(
            f"Se esperaban 15 imagenes, hay {len(seleccion)}"
        )

    nombres = [fila["archivo"] for fila in seleccion]

    if len(set(nombres)) != 15:
        raise ValueError("Hay imagenes repetidas en el CSV.")

    resultados = []

    for numero, nombre in enumerate(nombres, start=1):
        print(f"\n[{numero:02d}/15] Procesando {nombre}...")

        original = cargar_rgb(INPUT / nombre)
        referencia = cargar_rgb(GT / nombre)

        if original.shape != referencia.shape:
            raise ValueError(
                f"Dimensiones diferentes: {nombre}"
            )

        alto_original, ancho_original = original.shape[:2]

        alto = (
            alto_original // FACTOR_RECORTE
        ) * FACTOR_RECORTE

        ancho = (
            ancho_original // FACTOR_RECORTE
        ) * FACTOR_RECORTE

        original = original[:alto, :ancho]
        referencia = referencia[:alto, :ancho]

        inicio = time.perf_counter()
        mejorada = aplicar_clahe(original)
        tiempo = time.perf_counter() - inicio

        Image.fromarray(mejorada).save(
            IMAGENES / nombre
        )

        psnr_input, ssim_input = evaluar(
            original, referencia
        )

        psnr_clahe, ssim_clahe = evaluar(
            mejorada, referencia
        )

        resultado = {
            "archivo": nombre,
            "ancho": ancho,
            "alto": alto,
            "psnr_input": round(psnr_input, 4),
            "psnr_clahe": round(psnr_clahe, 4),
            "diferencia_psnr": round(
                psnr_clahe - psnr_input, 4
            ),
            "ssim_input": round(ssim_input, 4),
            "ssim_clahe": round(ssim_clahe, 4),
            "diferencia_ssim": round(
                ssim_clahe - ssim_input, 4
            ),
            "tiempo_segundos": round(tiempo, 4)
        }

        resultados.append(resultado)

        print(
            f"PSNR: {psnr_input:.4f} "
            f"-> {psnr_clahe:.4f} dB"
        )
        print(
            f"SSIM: {ssim_input:.4f} "
            f"-> {ssim_clahe:.4f}"
        )
        print(f"Tiempo: {tiempo:.4f} s")

    ruta_csv = SALIDA / "resultados_15_clahe.csv"

    with ruta_csv.open(
        "w", encoding="utf-8-sig", newline=""
    ) as archivo:
        escritor = csv.DictWriter(
            archivo,
            fieldnames=list(resultados[0].keys())
        )
        escritor.writeheader()
        escritor.writerows(resultados)

    mejoras_psnr = sum(
        r["diferencia_psnr"] > 0
        for r in resultados
    )

    mejoras_ssim = sum(
        r["diferencia_ssim"] > 0
        for r in resultados
    )

    promedio_psnr = np.mean([
        r["diferencia_psnr"] for r in resultados
    ])

    promedio_ssim = np.mean([
        r["diferencia_ssim"] for r in resultados
    ])

    promedio_tiempo = np.mean([
        r["tiempo_segundos"] for r in resultados
    ])

    print("\n" + "=" * 60)
    print("RESUMEN FINAL DE CLAHE")
    print("=" * 60)
    print(f"Imagenes procesadas: {len(resultados)}")
    print(f"Mejoras en PSNR: {mejoras_psnr}/15")
    print(f"Mejoras en SSIM: {mejoras_ssim}/15")
    print(f"Variacion media PSNR: {promedio_psnr:+.4f} dB")
    print(f"Variacion media SSIM: {promedio_ssim:+.4f}")
    print(f"Tiempo medio: {promedio_tiempo:.4f} s")
    print(f"CSV guardado en: {ruta_csv}")
    print(f"Imagenes guardadas en: {IMAGENES}")


if __name__ == "__main__":
    main()
