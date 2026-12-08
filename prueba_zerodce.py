from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

# ==========================================
# UBICACIÓN DEL PROYECTO
# ==========================================

BASE = Path(__file__).resolve().parent

MODELO_DIR = BASE / "Zero-DCE_extension" / "Zero-DCE++"

sys.path.insert(0, str(MODELO_DIR))

from model import enhance_net_nopool


# ==========================================
# SELECCIONAR IMAGEN DE PRUEBA
# ==========================================

# Cambia este nombre para probar otras imágenes
NOMBRE_IMAGEN = "126_0_.png"

imagen_path = (
    MODELO_DIR / "data" / "test_data" / "real" / NOMBRE_IMAGEN
)

print("====================================")
print("VERIFICACIÓN DE LA IMAGEN")
print("====================================")
print("Imagen seleccionada:", NOMBRE_IMAGEN)
print("Ruta completa:", imagen_path)
print("¿Existe el archivo?:", imagen_path.is_file())

if not imagen_path.is_file():
    print("\nERROR: No se encontró la imagen.")
    print("Archivos disponibles:")

    carpeta = imagen_path.parent

    if carpeta.exists():
        for archivo in sorted(carpeta.glob("*.png"))[:30]:
            print(" -", archivo.name)

    sys.exit(1)


# ==========================================
# PESOS DEL MODELO
# ==========================================

pesos_path = (
    MODELO_DIR
    / "snapshots_Zero_DCE++"
    / "Epoch99.pth"
)

if not pesos_path.is_file():
    print("ERROR: No se encontraron los pesos del modelo.")
    sys.exit(1)


# ==========================================
# CARPETA DE RESULTADOS
# ==========================================

resultados = BASE / "resultados"
resultados.mkdir(exist_ok=True)

# Cada imagen tendrá sus propios resultados
nombre_base = imagen_path.stem

ruta_original = resultados / f"{nombre_base}_original.png"
ruta_mejorada = resultados / f"{nombre_base}_mejorada.png"


# ==========================================
# CARGAR ZERO-DCE++ EN CPU
# ==========================================

dispositivo = torch.device("cpu")

modelo = enhance_net_nopool(1).to(dispositivo)

pesos = torch.load(
    pesos_path,
    map_location=dispositivo,
    weights_only=True
)

modelo.load_state_dict(pesos, strict=True)
modelo.eval()

print("\nMODELO ZERO-DCE++ CARGADO CORRECTAMENTE")


# ==========================================
# ABRIR LA IMAGEN ORIGINAL
# ==========================================

imagen = Image.open(imagen_path).convert("RGB")

print("Resolución:", imagen.size)

imagen.save(ruta_original)

print("Imagen original guardada:", ruta_original.name)


# ==========================================
# CONVERTIR IMAGEN A TENSOR
# ==========================================

array = np.asarray(
    imagen,
    dtype=np.float32
) / 255.0

tensor = torch.from_numpy(array)
tensor = tensor.permute(2, 0, 1).unsqueeze(0)
tensor = tensor.to(dispositivo)


# ==========================================
# MEJORAR ILUMINACIÓN CON ZERO-DCE++
# ==========================================

print("\nProcesando imagen...")

inicio = time.perf_counter()

with torch.inference_mode():
    imagen_mejorada, _ = modelo(tensor)

tiempo = time.perf_counter() - inicio


# ==========================================
# CONVERTIR RESULTADO A IMAGEN
# ==========================================

imagen_mejorada = imagen_mejorada.clamp(0, 1)

resultado = (
    imagen_mejorada
    .squeeze(0)
    .permute(1, 2, 0)
    .cpu()
    .numpy()
)

resultado = (resultado * 255).round().astype(np.uint8)

Image.fromarray(resultado).save(ruta_mejorada)


# ==========================================
# MOSTRAR RESULTADOS
# ==========================================

print("\n====================================")
print("PROCESAMIENTO COMPLETADO")
print("====================================")

print("Imagen procesada:", NOMBRE_IMAGEN)
print(f"Tiempo de procesamiento: {tiempo:.3f} segundos")

print("\nArchivos generados:")
print("Original:", ruta_original)
print("Mejorada:", ruta_mejorada)

print("\nRevisa la carpeta 'resultados'.")
