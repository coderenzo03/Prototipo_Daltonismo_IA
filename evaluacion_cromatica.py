
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2lab, deltaE_ciede2000

# ==========================================
# 1. CONFIGURACION
# ==========================================

BASE = Path(__file__).resolve().parent
RESULTADOS = BASE / "resultados"

NOMBRE_IMAGEN = "126_0__"

# Cantidad de pares para esta prueba exploratoria
NUM_PARES = 30
SEMILLA = 42

# ==========================================
# 2. FUNCIONES
# ==========================================

def cargar_imagen(nombre):
    ruta = RESULTADOS / nombre

    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontro la imagen: {ruta}"
        )

    return np.asarray(
        Image.open(ruta).convert("RGB"),
        dtype=np.float32
    ) / 255.0


def seleccionar_pares(imagen, cantidad=30):
    """
    Seleccion exploratoria reproducible.
    No corresponde todavia al procedimiento
    definitivo de seleccion cromatica.
    """
    alto, ancho, _ = imagen.shape
    total = alto * ancho

    rng = np.random.default_rng(SEMILLA)

    indices = rng.choice(
        total,
        size=cantidad * 2,
        replace=False
    )

    pares = indices.reshape(cantidad, 2)

    return pares


def calcular_diferenciacion(imagen, pares):
    lab = rgb2lab(imagen)
    pixeles = lab.reshape(-1, 3)

    colores_a = pixeles[pares[:, 0]]
    colores_b = pixeles[pares[:, 1]]

    diferencias = deltaE_ciede2000(
        colores_a,
        colores_b
    )

    return float(np.mean(diferencias))


# ==========================================
# 3. CARGAR IMAGEN DE REFERENCIA
# ==========================================

original = cargar_imagen(
    f"{NOMBRE_IMAGEN}mejorada.png"
)

pares = seleccionar_pares(
    original,
    NUM_PARES
)

print("\nEVALUACION CROMATICA EXPLORATORIA")
print("=" * 45)
print(f"Imagen: {NOMBRE_IMAGEN}")
print(f"Pares de pixeles: {NUM_PARES}")

# ==========================================
# 4. COMPARAR PROTANOPIA Y DEUTERANOPIA
# ==========================================

for tipo in ["protanopia", "deuteranopia"]:

    sin_correccion = cargar_imagen(
        f"{NOMBRE_IMAGEN}{tipo}.png"
    )

    con_correccion = cargar_imagen(
        f"{NOMBRE_IMAGEN}corregida_simulada_{tipo}.png"
    )

    if (
        sin_correccion.shape != original.shape
        or con_correccion.shape != original.shape
    ):
        raise ValueError(
            "Las imagenes deben tener las mismas dimensiones"
        )

    valor_antes = calcular_diferenciacion(
        sin_correccion,
        pares
    )

    valor_despues = calcular_diferenciacion(
        con_correccion,
        pares
    )

    cambio = valor_despues - valor_antes

    print(f"\n{tipo.upper()}")
    print(f"Sin correccion: {valor_antes:.4f}")
    print(f"Con correccion: {valor_despues:.4f}")
    print(f"Cambio: {cambio:+.4f}")

    if cambio > 0:
        print("Mayor separacion cromatica estimada")
    elif cambio < 0:
        print("Menor separacion cromatica estimada")
    else:
        print("Sin cambio en el promedio")

print("\nEVALUACION COMPLETADA")
