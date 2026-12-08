
from pathlib import Path

import numpy as np
from PIL import Image
from daltonlens import simulate

# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

BASE = Path(__file__).resolve().parent

resultados = BASE / "resultados"
resultados.mkdir(exist_ok=True)

NOMBRE_IMAGEN = "126_0__"

imagen_path = resultados / f"{NOMBRE_IMAGEN}mejorada.png"

if not imagen_path.is_file():
    raise FileNotFoundError(
        f"No se encontró la imagen: {imagen_path}"
    )

# Parámetros iniciales para pruebas piloto.
# Todavía no son parámetros validados.
ALFA_MAX = 0.8
TAU = 0.25

if not (0.0 <= ALFA_MAX <= 1.0):
    raise ValueError("ALFA_MAX debe estar entre 0 y 1.")

if TAU <= 0:
    raise ValueError("TAU debe ser mayor que cero.")

# Matrices experimentales de redistribución.
# Se mantienen los valores iniciales para
# poder comparar resultados sin cambiar
# varios factores simultáneamente.

MATRICES = {
    "protanopia": np.array([
        [0.0, 0.0, 0.0],
        [0.7, 1.0, 0.0],
        [0.7, 0.0, 1.0]
    ], dtype=np.float32),

    "deuteranopia": np.array([
        [1.0, 0.7, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.7, 1.0]
    ], dtype=np.float32)
}

# ==========================================
# 2. CONVERSIONES sRGB / RGB LINEAL
# ==========================================

def srgb_a_lineal(x):
    """
    Convierte valores sRGB normalizados
    al espacio RGB lineal.
    """
    x = np.asarray(x, dtype=np.float32)
    x = np.clip(x, 0.0, 1.0)

    return np.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4
    )


def lineal_a_srgb(x):
    """
    Convierte valores RGB lineales
    nuevamente al espacio sRGB.
    """
    x = np.asarray(x, dtype=np.float32)
    x = np.clip(x, 0.0, 1.0)

    return np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(x, 1.0 / 2.4) - 0.055
    )


def convertir_uint8(x):
    """
    Convierte valores normalizados
    a una imagen de 8 bits.
    """
    return np.round(
        np.clip(x, 0.0, 1.0) * 255.0
    ).astype(np.uint8)


# ==========================================
# 3. CARGAR IMAGEN
# ==========================================

imagen = Image.open(imagen_path).convert("RGB")

original = np.asarray(
    imagen,
    dtype=np.uint8
)

print("=" * 55)
print("PROTOTIPO DE CORRECCIÓN CROMÁTICA ADAPTATIVA")
print("=" * 55)

print(f"\nImagen de entrada: {imagen_path.name}")
print(f"Resolución: {imagen.width} x {imagen.height}")
print(f"ALFA_MAX: {ALFA_MAX}")
print(f"TAU: {TAU}")

# Modelo de simulación cromática
simulador = simulate.Simulator_Machado2009()

TIPOS = {
    "protanopia": simulate.Deficiency.PROTAN,
    "deuteranopia": simulate.Deficiency.DEUTAN
}

# Convertir la imagen de entrada una sola vez
x = srgb_a_lineal(
    original.astype(np.float32) / 255.0
)

# ==========================================
# 4. CORRECCIÓN ADAPTATIVA
# ==========================================

for nombre, deficiencia in TIPOS.items():

    print("\n" + "=" * 55)
    print(f"PROCESANDO: {nombre.upper()}")
    print("=" * 55)

    # --------------------------------------
    # 4.1. Simulación inicial
    # --------------------------------------

    simulada = simulador.simulate_cvd(
        original,
        deficiencia,
        severity=1.0
    )

    simulada = np.asarray(
        simulada,
        dtype=np.uint8
    )

    # Convertir simulación a RGB lineal
    xv = srgb_a_lineal(
        simulada.astype(np.float32) / 255.0
    )

    # --------------------------------------
    # 4.2. Error cromático estimado
    # --------------------------------------

    error = x - xv

    magnitud = np.linalg.norm(
        error,
        axis=2,
        keepdims=True
    )

    # --------------------------------------
    # 4.3. Redistribución del error
    # --------------------------------------

    matriz = MATRICES[nombre]

    correccion = error @ matriz.T

    # --------------------------------------
    # 4.4. Intensidad adaptativa
    # --------------------------------------

    alfa = ALFA_MAX * np.minimum(
        1.0,
        magnitud / TAU
    )

    # --------------------------------------
    # 4.5. Aplicar corrección
    # --------------------------------------

    corregida_sin_recorte = (
        x + alfa * correccion
    )

    corregida_lineal = np.clip(
        corregida_sin_recorte,
        0.0,
        1.0
    )

    # --------------------------------------
    # 4.6. Diagnóstico del algoritmo
    # --------------------------------------

    print("\nDIAGNÓSTICO DE CORRECCIÓN")
    print("-" * 40)

    print(
        f"Error cromático promedio: "
        f"{np.mean(magnitud):.6f}"
    )

    print(
        f"Error cromático máximo: "
        f"{np.max(magnitud):.6f}"
    )

    print(
        f"Alfa promedio: "
        f"{np.mean(alfa):.6f}"
    )

    print(
        f"Alfa máximo observado: "
        f"{np.max(alfa):.6f}"
    )

    print(
        f"Corrección promedio antes de recorte: "
        f"{np.mean(np.abs(alfa * correccion)):.6f}"
    )

    print(
        f"Cambio RGB lineal promedio: "
        f"{np.mean(np.abs(corregida_lineal - x)):.6f}"
    )

    porcentaje_saturado = (
        np.mean(
            np.any(
                corregida_sin_recorte != corregida_lineal,
                axis=2
            )
        ) * 100.0
    )

    print(
        f"Píxeles afectados por recorte: "
        f"{porcentaje_saturado:.2f}%"
    )

    # --------------------------------------
    # 4.7. Regresar a sRGB
    # --------------------------------------

    corregida = convertir_uint8(
        lineal_a_srgb(corregida_lineal)
    )

    # Diferencia entre imágenes de 8 bits
    diferencia_uint8 = np.abs(
        corregida.astype(np.int16) -
        original.astype(np.int16)
    )

    cambio_promedio = np.mean(
        diferencia_uint8
    )

    pixeles_modificados = np.any(
        corregida != original,
        axis=2
    )

    porcentaje_modificados = (
        np.mean(pixeles_modificados) * 100.0
    )

    print("\nDIAGNÓSTICO DE IMAGEN FINAL")
    print("-" * 40)

    print(
        f"Cambio promedio por canal (0-255): "
        f"{cambio_promedio:.4f}"
    )

    print(
        f"Píxeles modificados: "
        f"{porcentaje_modificados:.2f}%"
    )

    # --------------------------------------
    # 4.8. Simular imagen corregida
    # --------------------------------------

    corregida_simulada = simulador.simulate_cvd(
        corregida,
        deficiencia,
        severity=1.0
    )

    corregida_simulada = np.asarray(
        corregida_simulada,
        dtype=np.uint8
    )

    # --------------------------------------
    # 4.9. Guardar resultados
    # --------------------------------------

    ruta_corregida = (
        resultados /
        f"{NOMBRE_IMAGEN}corregida_{nombre}.png"
    )

    ruta_simulada = (
        resultados /
        f"{NOMBRE_IMAGEN}corregida_simulada_{nombre}.png"
    )

    Image.fromarray(corregida).save(
        ruta_corregida
    )

    Image.fromarray(corregida_simulada).save(
        ruta_simulada
    )

    print("\nARCHIVOS GENERADOS")
    print("-" * 40)

    print(
        f"Imagen corregida: "
        f"{ruta_corregida.name}"
    )

    print(
        f"Simulación corregida: "
        f"{ruta_simulada.name}"
    )

# ==========================================
# 5. FINALIZACIÓN
# ==========================================

print("\n" + "=" * 55)
print("PROCESAMIENTO COMPLETADO")
print("=" * 55)

print("\nLos resultados se guardaron en:")
print(resultados)

print(
    "\nNota: los parámetros y matrices utilizados "
    "son experimentales y requieren validación."
)
