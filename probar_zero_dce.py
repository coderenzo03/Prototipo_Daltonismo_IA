
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

# Rutas del proyecto
BASE = Path(__file__).resolve().parent

CARPETA_IA = BASE / "Zero-DCE_extension" / "Zero-DCE++"
PESOS = CARPETA_IA / "snapshots_Zero_DCE++" / "Epoch99.pth"

ENTRADA = BASE / "dataset_lol_v2" / "Test" / "Input" / "00768.png"

SALIDA = BASE / "resultados_ia"
SALIDA.mkdir(parents=True, exist_ok=True)

ARCHIVO_SALIDA = SALIDA / "00768_mejorada.png"

# Importar la arquitectura de Zero-DCE++
sys.path.insert(0, str(CARPETA_IA))
import model

# Configurar CPU o GPU
dispositivo = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 55)
print("PRUEBA DE INTELIGENCIA ARTIFICIAL ZERO-DCE++")
print("=" * 55)
print("Dispositivo:", dispositivo)
print("Imagen:", ENTRADA.name)

if not PESOS.exists():
    raise FileNotFoundError(f"No se encontraron los pesos: {PESOS}")

if not ENTRADA.exists():
    raise FileNotFoundError(f"No se encontro la imagen: {ENTRADA}")

# Cargar el modelo preentrenado
FACTOR_ESCALA = 12

red = model.enhance_net_nopool(FACTOR_ESCALA).to(dispositivo)

estado = torch.load(
    PESOS,
    map_location=dispositivo,
    weights_only=True
)

red.load_state_dict(estado)
red.eval()

print("Modelo cargado correctamente.")

# Preparar imagen
with Image.open(ENTRADA) as img:
    imagen = np.asarray(
        img.convert("RGB"), dtype=np.float32
    ) / 255.0

alto_original, ancho_original = imagen.shape[:2]

alto = (alto_original // FACTOR_ESCALA) * FACTOR_ESCALA
ancho = (ancho_original // FACTOR_ESCALA) * FACTOR_ESCALA

if alto == 0 or ancho == 0:
    raise ValueError("La imagen es demasiado pequena.")

imagen = imagen[:alto, :ancho, :]

tensor = torch.from_numpy(
    imagen.copy()
).permute(2, 0, 1).unsqueeze(0).to(dispositivo)

print(f"Resolucion original: {ancho_original} x {alto_original}")
print(f"Resolucion procesada: {ancho} x {alto}")

# Ejecutar inteligencia artificial
print("\nProcesando imagen con Zero-DCE++...")

inicio = time.perf_counter()

with torch.inference_mode():
    imagen_mejorada, mapa_parametros = red(tensor)

tiempo = time.perf_counter() - inicio

# Guardar resultado
resultado = (
    imagen_mejorada
    .clamp(0, 1)
    .squeeze(0)
    .permute(1, 2, 0)
    .cpu()
    .numpy()
)

resultado = (resultado * 255.0).round().astype(np.uint8)

Image.fromarray(resultado).save(ARCHIVO_SALIDA)

print("\n" + "=" * 55)
print("PROCESAMIENTO FINALIZADO")
print("=" * 55)
print(f"Tiempo: {tiempo:.4f} segundos")
print(f"Imagen guardada: {ARCHIVO_SALIDA}")
print(f"Resolucion de salida: {ancho} x {alto}")
