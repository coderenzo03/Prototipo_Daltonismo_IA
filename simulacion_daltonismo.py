
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from daltonlens import simulate

# ==========================================
# 1. CONFIGURACION
# ==========================================

BASE = Path(__file__).resolve().parent
resultados = BASE / "resultados"
resultados.mkdir(exist_ok=True)

NOMBRE_IMAGEN = "126_0__"
imagen_path = resultados / f"{NOMBRE_IMAGEN}mejorada.png"

if not imagen_path.is_file():
    raise FileNotFoundError(
        f"No se encontro la imagen: {imagen_path}"
    )

# ==========================================
# 2. ABRIR IMAGEN
# ==========================================

imagen = Image.open(imagen_path).convert("RGB")
array = np.asarray(imagen, dtype=np.uint8)

# ==========================================
# 3. SIMULAR DALTONISMO
# ==========================================

simulador = simulate.Simulator_Machado2009()

protanopia = simulador.simulate_cvd(
    array,
    simulate.Deficiency.PROTAN,
    severity=1.0
)

deuteranopia = simulador.simulate_cvd(
    array,
    simulate.Deficiency.DEUTAN,
    severity=1.0
)

imagen_protanopia = Image.fromarray(protanopia)
imagen_deuteranopia = Image.fromarray(deuteranopia)

# Guardar simulaciones individuales
imagen_protanopia.save(
    resultados / f"{NOMBRE_IMAGEN}protanopia.png"
)

imagen_deuteranopia.save(
    resultados / f"{NOMBRE_IMAGEN}deuteranopia.png"
)

# ==========================================
# 4. CALCULAR DIFERENCIAS
# ==========================================

diferencia = np.abs(
    protanopia.astype(np.int16)
    - deuteranopia.astype(np.int16)
)

print("Diferencia promedio:", round(float(diferencia.mean()), 4))
print("Diferencia maxima:", int(diferencia.max()))

# ==========================================
# 5. CREAR COMPARACION VISUAL
# ==========================================

# Reducir las imagenes solo para visualizacion
ANCHO_PANEL = 360
ALTO_TITULO = 55

alto_panel = round(imagen.height * ANCHO_PANEL / imagen.width)

imagenes = [
    imagen,
    imagen_protanopia,
    imagen_deuteranopia
]

titulos = [
    "ORIGINAL MEJORADA",
    "PROTANOPIA",
    "DEUTERANOPIA"
]

comparacion = Image.new(
    "RGB",
    (ANCHO_PANEL * 3, alto_panel + ALTO_TITULO),
    "white"
)

dibujo = ImageDraw.Draw(comparacion)

for i, (img, titulo) in enumerate(zip(imagenes, titulos)):
    x = i * ANCHO_PANEL

    img_redimensionada = img.resize(
        (ANCHO_PANEL, alto_panel),
        Image.Resampling.LANCZOS
    )

    comparacion.paste(
        img_redimensionada,
        (x, ALTO_TITULO)
    )

    dibujo.text(
        (x + 12, 18),
        titulo,
        fill="black"
    )

# Guardar comparacion
ruta_comparacion = resultados / f"{NOMBRE_IMAGEN}comparacion.png"
comparacion.save(ruta_comparacion)

print("\nSIMULACION COMPLETADA")
print("Comparacion guardada en:", ruta_comparacion)
