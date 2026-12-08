
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

BASE = Path(__file__).resolve().parent

INPUT = BASE / "dataset_lol_v2" / "Test" / "Input"
GT = BASE / "dataset_lol_v2" / "Test" / "GT"

SALIDA = BASE / "catalogo_dataset"
SALIDA.mkdir(exist_ok=True)

archivos = sorted(
    [p.name for p in INPUT.glob("*.png")
     if (GT / p.name).is_file()]
)

# 10 parejas por página
POR_PAGINA = 10

ANCHO_IMAGEN = 250
ALTO_IMAGEN = 190
MARGEN = 20
ALTO_FILA = 245

total_paginas = math.ceil(len(archivos) / POR_PAGINA)

for pagina in range(total_paginas):

    seleccion = archivos[
        pagina * POR_PAGINA:
        (pagina + 1) * POR_PAGINA
    ]

    ancho = ANCHO_IMAGEN * 2 + MARGEN * 3
    alto = ALTO_FILA * len(seleccion) + 60

    catalogo = Image.new(
        "RGB", (ancho, alto), "white"
    )

    dibujo = ImageDraw.Draw(catalogo)

    dibujo.text(
        (MARGEN, 15),
        f"LOL-v2-real - Pagina {pagina + 1}",
        fill="black"
    )

    for i, nombre in enumerate(seleccion):

        y = 50 + i * ALTO_FILA

        imagen_input = Image.open(
            INPUT / nombre
        ).convert("RGB")

        imagen_gt = Image.open(
            GT / nombre
        ).convert("RGB")

        imagen_input.thumbnail(
            (ANCHO_IMAGEN, ALTO_IMAGEN)
        )

        imagen_gt.thumbnail(
            (ANCHO_IMAGEN, ALTO_IMAGEN)
        )

        catalogo.paste(
            imagen_input, (MARGEN, y + 25)
        )

        catalogo.paste(
            imagen_gt,
            (ANCHO_IMAGEN + MARGEN * 2, y + 25)
        )

        dibujo.text(
            (MARGEN, y),
            f"{nombre} - INPUT",
            fill="black"
        )

        dibujo.text(
            (ANCHO_IMAGEN + MARGEN * 2, y),
            "GT",
            fill="black"
        )

    ruta = SALIDA / f"catalogo_{pagina + 1:02d}.jpg"

    catalogo.save(ruta, quality=90)

    print(f"Generado: {ruta.name}")

print("\nCATALOGO COMPLETADO")
print(f"Parejas incluidas: {len(archivos)}")
print(f"Paginas generadas: {total_paginas}")
print(f"Ubicacion: {SALIDA}")
