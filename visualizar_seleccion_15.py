
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv
import math

# ==========================================
# 1. CONFIGURACION DE RUTAS
# ==========================================

BASE = Path(__file__).resolve().parent

INPUT = BASE / "dataset_lol_v2" / "Test" / "Input"
GT = BASE / "dataset_lol_v2" / "Test" / "GT"

SALIDA = BASE / "seleccion_dataset"
CSV_SELECCION = SALIDA / "propuesta_15_imagenes.csv"

SALIDA.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LEER LAS 15 IMAGENES SELECCIONADAS
# ==========================================

with open(CSV_SELECCION, "r", encoding="utf-8-sig") as archivo:
    lector = csv.DictReader(archivo)
    seleccion = list(lector)

print("=" * 55)
print("CATALOGO VISUAL DE LAS 15 IMAGENES")
print("=" * 55)

print(f"\nImagenes encontradas: {len(seleccion)}")

# ==========================================
# 3. CONFIGURAR EL CATALOGO
# ==========================================

ANCHO_IMAGEN = 260
ALTO_IMAGEN = 200

MARGEN = 20
ESPACIO = 15
ALTO_TITULO = 65

COLUMNAS = 2
FILAS = math.ceil(len(seleccion) / COLUMNAS)

ANCHO_TARJETA = ANCHO_IMAGEN * 2 + ESPACIO * 3
ALTO_TARJETA = ALTO_IMAGEN + ALTO_TITULO + 30

ANCHO_CATALOGO = (
    COLUMNAS * ANCHO_TARJETA
    + (COLUMNAS + 1) * MARGEN
)

ALTO_CATALOGO = (
    FILAS * ALTO_TARJETA
    + (FILAS + 1) * MARGEN
)

catalogo = Image.new(
    "RGB",
    (ANCHO_CATALOGO, ALTO_CATALOGO),
    (245, 245, 245)
)

dibujo = ImageDraw.Draw(catalogo)

try:
    fuente = ImageFont.truetype("arial.ttf", 18)
    fuente_pequena = ImageFont.truetype("arial.ttf", 15)
except OSError:
    fuente = ImageFont.load_default()
    fuente_pequena = ImageFont.load_default()

# ==========================================
# 4. GENERAR LAS TARJETAS
# ==========================================

for indice, fila in enumerate(seleccion):

    nombre = fila["archivo"]

    ruta_input = INPUT / nombre
    ruta_gt = GT / nombre

    if not ruta_input.exists() or not ruta_gt.exists():
        print(f"ADVERTENCIA: Falta la pareja {nombre}")
        continue

    columna = indice % COLUMNAS
    fila_catalogo = indice // COLUMNAS

    x = MARGEN + columna * (ANCHO_TARJETA + MARGEN)
    y = MARGEN + fila_catalogo * (ALTO_TARJETA + MARGEN)

    dibujo.rectangle(
        [
            x,
            y,
            x + ANCHO_TARJETA,
            y + ALTO_TARJETA
        ],
        fill=(255, 255, 255),
        outline=(190, 190, 190),
        width=2
    )

    dibujo.text(
        (x + 15, y + 10),
        f"{indice + 1:02d}. {nombre}",
        fill=(20, 20, 20),
        font=fuente
    )

    dibujo.text(
        (x + ESPACIO, y + 40),
        "INPUT - Baja iluminacion",
        fill=(60, 60, 60),
        font=fuente_pequena
    )

    dibujo.text(
        (x + ANCHO_IMAGEN + ESPACIO * 2, y + 40),
        "GT - Referencia",
        fill=(60, 60, 60),
        font=fuente_pequena
    )

    with Image.open(ruta_input) as img:
        imagen_input = img.convert("RGB")
        imagen_input.thumbnail(
            (ANCHO_IMAGEN, ALTO_IMAGEN)
        )

    with Image.open(ruta_gt) as img:
        imagen_gt = img.convert("RGB")
        imagen_gt.thumbnail(
            (ANCHO_IMAGEN, ALTO_IMAGEN)
        )

    x_input = x + ESPACIO
    x_gt = x + ANCHO_IMAGEN + ESPACIO * 2

    y_imagen = y + ALTO_TITULO

    catalogo.paste(
        imagen_input,
        (x_input, y_imagen)
    )

    catalogo.paste(
        imagen_gt,
        (x_gt, y_imagen)
    )

    print(
        f"[{indice + 1:02d}/{len(seleccion):02d}] "
        f"{nombre} agregada"
    )

# ==========================================
# 5. GUARDAR EL CATALOGO
# ==========================================

RUTA_CATALOGO = SALIDA / "catalogo_seleccion_15.jpg"

catalogo.save(
    RUTA_CATALOGO,
    quality=95
)

print("\n" + "=" * 55)
print("CATALOGO GENERADO CORRECTAMENTE")
print("=" * 55)

print(f"\nArchivo: {RUTA_CATALOGO}")

print("\nREVISION VISUAL PENDIENTE")
