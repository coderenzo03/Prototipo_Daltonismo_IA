
from pathlib import Path
from huggingface_hub import snapshot_download

# Carpeta principal del proyecto
BASE = Path(__file__).resolve().parent

# Destino del dataset
DESTINO = BASE / "dataset_lol_v2"

print("=" * 55)
print("DESCARGA DEL DATASET LOL-V2-REAL")
print("=" * 55)

print("\nDescargando las imágenes del conjunto Test...")

snapshot_download(
    repo_id="pkrushith/lolv2-real",
    repo_type="dataset",
    local_dir=DESTINO,
    allow_patterns=[
        "Test/Input/*.png",
        "Test/GT/*.png"
    ]
)

print("\nDescarga finalizada.")

# Verificar las imágenes descargadas
carpeta_input = DESTINO / "Test" / "Input"
carpeta_gt = DESTINO / "Test" / "GT"

imagenes_input = sorted(carpeta_input.glob("*.png"))
imagenes_gt = sorted(carpeta_gt.glob("*.png"))

nombres_input = {imagen.name for imagen in imagenes_input}
nombres_gt = {imagen.name for imagen in imagenes_gt}

parejas = nombres_input & nombres_gt

print("\nRESULTADOS DE VERIFICACIÓN")
print("-" * 40)
print(f"Imágenes Input: {len(imagenes_input)}")
print(f"Imágenes GT: {len(imagenes_gt)}")
print(f"Parejas coincidentes: {len(parejas)}")

if len(imagenes_input) == 100 and len(imagenes_gt) == 100 and len(parejas) == 100:
    print("\nDataset completo: 100 parejas verificadas.")
else:
    print("\nATENCIÓN: revisar cantidad y correspondencia de imágenes.")
    print(f"Sin referencia GT: {sorted(nombres_input - nombres_gt)}")
    print(f"Sin imagen Input: {sorted(nombres_gt - nombres_input)}")

print(f"\nUbicación: {DESTINO}")
