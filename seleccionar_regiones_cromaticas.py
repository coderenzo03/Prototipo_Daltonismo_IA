
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv

# ==========================================
# 1. CONFIGURACION
# ==========================================

BASE = Path(__file__).resolve().parent

ENTRADA = (
    BASE / "resultados_ia"
    / "evaluacion_15"
    / "imagenes_mejoradas"
    / "00756.png"
)

SALIDA = (
    BASE / "resultados_cromaticos"
    / "prueba_piloto"
)

SALIDA.mkdir(parents=True, exist_ok=True)

# Coordenadas candidatas en la imagen original
# Formato: identificador, x, y
REGIONES = [
    ("R1", 238, 142),
    ("R2", 285, 165),
    ("R3", 355, 125),
    ("R4", 365, 195),
    ("R5", 334, 280),
    ("R6", 498, 145),
]
RADIO = 4

# ==========================================
# 2. CARGAR IMAGEN
# ==========================================

if not ENTRADA.is_file():
    raise FileNotFoundError(
        f"No se encontro: {ENTRADA}"
    )

imagen = Image.open(ENTRADA).convert("RGB")

# Ampliacion para facilitar la revision
ESCALA = 2

imagen_grande = imagen.resize(
    (imagen.width * ESCALA, imagen.height * ESCALA),
    Image.Resampling.NEAREST
)

dibujo = ImageDraw.Draw(imagen_grande)

# ==========================================
# 3. MARCAR REGIONES
# ==========================================

for identificador, x, y in REGIONES:

    if not (
        RADIO <= x < imagen.width - RADIO
        and RADIO <= y < imagen.height - RADIO
    ):
        raise ValueError(
            f"Region fuera de la imagen: {identificador}"
        )

    x1 = (x - RADIO) * ESCALA
    y1 = (y - RADIO) * ESCALA
    x2 = (x + RADIO) * ESCALA
    y2 = (y + RADIO) * ESCALA

    dibujo.rectangle(
        (x1, y1, x2, y2),
        outline="yellow",
        width=3
    )

    dibujo.text(
        (x2 + 5, y1 - 5),
        identificador,
        fill="yellow",
        stroke_width=2,
        stroke_fill="black"
    )

# ==========================================
# 4. GUARDAR RESULTADOS
# ==========================================

RUTA_IMAGEN = SALIDA / "00756_regiones_candidatas.png"
RUTA_CSV = SALIDA / "00756_regiones_candidatas.csv"

imagen_grande.save(RUTA_IMAGEN)

with open(
    RUTA_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    escritor = csv.writer(archivo)
    escritor.writerow(
        ["region", "x", "y", "radio"]
    )

    for identificador, x, y in REGIONES:
        escritor.writerow(
            [identificador, x, y, RADIO]
        )

print("=" * 55)
print("SELECCION DE REGIONES CROMATICAS")
print("=" * 55)
print("Imagen:", ENTRADA.name)
print("Regiones candidatas:", len(REGIONES))
print("Radio:", RADIO, "pixeles")
print("\nImagen generada:", RUTA_IMAGEN)
print("Coordenadas guardadas:", RUTA_CSV)
print("\nPENDIENTE: verificar visualmente las regiones.")
