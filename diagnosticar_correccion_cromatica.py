
from pathlib import Path

import numpy as np
from PIL import Image
from daltonlens import simulate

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

ALFA_MAX = 0.8
TAU = 0.25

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
# 2. FUNCIONES
# ==========================================

def srgb_a_lineal(x):
    x = np.clip(x, 0.0, 1.0)

    return np.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4
    )


def diagnosticar(nombre, deficiencia, imagen, simulador):

    original = imagen.astype(np.float32) / 255.0
    x = srgb_a_lineal(original)

    simulada = simulador.simulate_cvd(
        imagen,
        deficiencia,
        severity=1.0
    )

    xv = srgb_a_lineal(
        np.asarray(simulada, dtype=np.float32) / 255.0
    )

    error = x - xv

    magnitud = np.linalg.norm(
        error,
        axis=2,
        keepdims=True
    )

    correccion = error @ MATRICES[nombre].T

    alfa = ALFA_MAX * np.minimum(
        1.0,
        magnitud / TAU
    )

    propuesta = x + alfa * correccion

    # Valores que exceden el rango RGB lineal [0, 1]
    debajo = propuesta < 0.0
    encima = propuesta > 1.0

    pixeles_recortados = np.any(
        debajo | encima,
        axis=2
    )

    print("\n" + "=" * 55)
    print(nombre.upper())
    print("=" * 55)

    print(
        f"Error cromatico promedio: "
        f"{np.mean(magnitud):.6f}"
    )

    print(
        f"Alfa promedio: "
        f"{np.mean(alfa):.6f}"
    )

    print(
        f"Pixeles con recorte: "
        f"{np.mean(pixeles_recortados) * 100:.2f}%"
    )

    print(
        f"Valores por debajo de 0: "
        f"{np.mean(debajo) * 100:.2f}% de canales"
    )

    print(
        f"Valores por encima de 1: "
        f"{np.mean(encima) * 100:.2f}% de canales"
    )

    print(
        f"Valor minimo antes de recorte: "
        f"{np.min(propuesta):.6f}"
    )

    print(
        f"Valor maximo antes de recorte: "
        f"{np.max(propuesta):.6f}"
    )

    print("\nRECORTE POR CANAL")

    for indice, canal in enumerate(["R", "G", "B"]):

        porcentaje = np.mean(
            debajo[:, :, indice] | encima[:, :, indice]
        ) * 100

        print(
            f"Canal {canal}: {porcentaje:.2f}%"
        )


# ==========================================
# 3. EJECUCION
# ==========================================

if not ENTRADA.is_file():
    raise FileNotFoundError(
        f"No se encontro la imagen: {ENTRADA}"
    )

imagen = np.asarray(
    Image.open(ENTRADA).convert("RGB"),
    dtype=np.uint8
)

simulador = simulate.Simulator_Machado2009()

print("=" * 55)
print("DIAGNOSTICO DE CORRECCION CROMATICA")
print("=" * 55)
print("Imagen: 00756.png")
print("Resolucion:", imagen.shape[1], "x", imagen.shape[0])
print("ALFA_MAX:", ALFA_MAX)
print("TAU:", TAU)

diagnosticar(
    "protanopia",
    simulate.Deficiency.PROTAN,
    imagen,
    simulador
)

diagnosticar(
    "deuteranopia",
    simulate.Deficiency.DEUTAN,
    imagen,
    simulador
)

print("\nDIAGNOSTICO FINALIZADO")
print("No se modificaron las imagenes originales.")
