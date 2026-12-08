
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

BASE = Path(__file__).resolve().parent

RUTA_INPUT = BASE / "dataset_lol_v2" / "Test" / "Input" / "00768.png"
RUTA_GT = BASE / "dataset_lol_v2" / "Test" / "GT" / "00768.png"
RUTA_IA = BASE / "resultados_ia" / "00768_mejorada.png"

def cargar_imagen(ruta):
    with Image.open(ruta) as img:
        return np.asarray(img.convert("RGB"))

imagen_input = cargar_imagen(RUTA_INPUT)
imagen_gt = cargar_imagen(RUTA_GT)
imagen_ia = cargar_imagen(RUTA_IA)

# Alinear todas las imagenes al area procesada por la IA.
alto, ancho = imagen_ia.shape[:2]

if (imagen_input.shape[0] < alto or
        imagen_input.shape[1] < ancho or
        imagen_gt.shape[0] < alto or
        imagen_gt.shape[1] < ancho):
    raise ValueError("Las dimensiones no permiten comparar las imagenes.")

imagen_input = imagen_input[:alto, :ancho]
imagen_gt = imagen_gt[:alto, :ancho]

def evaluar(imagen, referencia):
    psnr = peak_signal_noise_ratio(
        referencia, imagen, data_range=255
    )
    ssim = structural_similarity(
        referencia,
        imagen,
        channel_axis=2,
        data_range=255
    )
    return psnr, ssim

psnr_input, ssim_input = evaluar(imagen_input, imagen_gt)
psnr_ia, ssim_ia = evaluar(imagen_ia, imagen_gt)

print("=" * 50)
print("EVALUACION DE ZERO-DCE++")
print("=" * 50)

print(f"Resolucion evaluada: {ancho} x {alto}")

print("\nIMAGEN ORIGINAL OSCURA VS GT")
print(f"PSNR: {psnr_input:.4f} dB")
print(f"SSIM: {ssim_input:.4f}")

print("\nZERO-DCE++ VS GT")
print(f"PSNR: {psnr_ia:.4f} dB")
print(f"SSIM: {ssim_ia:.4f}")

print("\nDIFERENCIA")
print(f"PSNR: {psnr_ia - psnr_input:+.4f} dB")
print(f"SSIM: {ssim_ia - ssim_input:+.4f}")
