
from pathlib import Path
from PIL import Image, ImageDraw

# 1. Rutas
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
    / "00756_puntos_numerados.png"
)

# 2. Coordenadas candidatas (x, y)
PUNTOS = {
    1: (170, 110),
    2: (290, 155),
    3: (375, 170),
    4: (285, 305),
}

# 3. Cargar imagen
if not ENTRADA.is_file():
    raise FileNotFoundError(
        f"No se encontro la imagen: {ENTRADA}"
    )

imagen = Image.open(ENTRADA).convert("RGB")
dibujo = ImageDraw.Draw(imagen)

# 4. Dibujar puntos numerados
RADIO = 7

for numero, (x, y) in PUNTOS.items():

    dibujo.ellipse(
        (x - RADIO, y - RADIO,
         x + RADIO, y + RADIO),
        fill="yellow",
        outline="black",
        width=2
    )

    dibujo.text(
        (x + 10, y - 12),
        str(numero),
        fill="yellow",
        stroke_width=2,
        stroke_fill="black"
    )

# 5. Guardar imagen
SALIDA.parent.mkdir(
    parents=True,
    exist_ok=True
)

imagen.save(SALIDA)

print("=" * 50)
print("PUNTOS CROMATICOS NUMERADOS")
print("=" * 50)

for numero, coordenadas in PUNTOS.items():
    print(f"Punto {numero}: {coordenadas}")

print("\nImagen guardada en:")
print(SALIDA)
print("\nProceso finalizado.")
