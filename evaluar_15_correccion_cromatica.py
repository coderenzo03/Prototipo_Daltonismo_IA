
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

SALIDA = (
    BASE / "resultados_cromaticos"
    / "prueba_piloto"
)

SALIDA.mkdir(parents=True, exist_ok=True)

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


def srgb_a_lineal(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4
    )


def lineal_a_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(x, 1.0 / 2.4) - 0.055
    )


def convertir_uint8(x):
    return np.round(
        np.clip(x, 0.0, 1.0) * 255
    ).astype(np.uint8)


def main():
    if not ENTRADA.is_file():
        raise FileNotFoundError(
            f"No se encontro la imagen: {ENTRADA}"
        )

    original = np.asarray(
        Image.open(ENTRADA).convert("RGB"),
        dtype=np.uint8
    )

    simulador = simulate.Simulator_Machado2009()

    tipos = {
        "protanopia": simulate.Deficiency.PROTAN,
        "deuteranopia": simulate.Deficiency.DEUTAN
    }

    x = srgb_a_lineal(
        original.astype(np.float32) / 255.0
    )

    print("=" * 55)
    print("PRUEBA PILOTO DE CORRECCION CROMATICA")
    print("=" * 55)
    print("Imagen: 00756.png")
    print("Resolucion:", original.shape[1], "x", original.shape[0])

    for nombre, deficiencia in tipos.items():
        simulada = np.asarray(
            simulador.simulate_cvd(
                original,
                deficiencia,
                severity=1.0
            ),
            dtype=np.uint8
        )

        xv = srgb_a_lineal(
            simulada.astype(np.float32) / 255.0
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

        sin_recorte = x + alfa * correccion
        corregida_lineal = np.clip(
            sin_recorte, 0.0, 1.0
        )

        corregida = convertir_uint8(
            lineal_a_srgb(corregida_lineal)
        )

        corregida_simulada = np.asarray(
            simulador.simulate_cvd(
                corregida,
                deficiencia,
                severity=1.0
            ),
            dtype=np.uint8
        )

        Image.fromarray(simulada).save(
            SALIDA / f"00756_sin_correccion_{nombre}.png"
        )

        Image.fromarray(corregida).save(
            SALIDA / f"00756_corregida_{nombre}.png"
        )

        Image.fromarray(corregida_simulada).save(
            SALIDA / f"00756_corregida_simulada_{nombre}.png"
        )

        porcentaje_modificados = (
            np.mean(np.any(corregida != original, axis=2))
            * 100.0
        )

        porcentaje_recorte = (
            np.mean(
                np.any(
                    sin_recorte != corregida_lineal,
                    axis=2
                )
            ) * 100.0
        )

        print(f"\n{nombre.upper()}")
        print(f"Error cromatico medio: {np.mean(magnitud):.6f}")
        print(f"Alfa promedio: {np.mean(alfa):.6f}")
        print(f"Pixeles modificados: {porcentaje_modificados:.2f}%")
        print(f"Pixeles afectados por recorte: {porcentaje_recorte:.2f}%")

    print("\nPRUEBA PILOTO FINALIZADA")
    print("Resultados guardados en:", SALIDA)
    print(
        "Nota: esta prueba verifica el funcionamiento "
        "del algoritmo, no su eficacia perceptual."
    )


if __name__ == "__main__":
    main()
