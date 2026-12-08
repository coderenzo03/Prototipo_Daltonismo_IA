
from pathlib import Path
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.color import rgb2lab, deltaE_ciede2000

# ============================================================
# CONFIGURACION
# ============================================================

BASE = Path(__file__).resolve().parent

CARPETA_GT = BASE / "dataset_lol_v2" / "Test" / "GT"

CARPETA_SALIDA = (
    BASE
    / "resultados_cromaticos"
    / "regiones_15_consolidadas"
)

CARPETA_CSV = CARPETA_SALIDA / "regiones_csv"
CARPETA_IMAGENES = CARPETA_SALIDA / "imagenes_marcadas"

CARPETA_CSV.mkdir(parents=True, exist_ok=True)
CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)

RADIO = 3
TAMANO_PARCHE = 7

# Umbrales exploratorios, no criterios clinicos validados.
UMBRAL_DESV_RGB = 18.0
UMBRAL_DELTAE_INTERNO = 10.0
UMBRAL_SIMILITUD = 5.0

# ============================================================
# COORDENADAS REVISADAS VISUALMENTE
# ============================================================

REGIONES = {
    "00768.png": {
        "R1": (352, 188),
        "R2": (392, 360),
        "R3": (54, 72),
        "R4": (296, 232),
        "R5": (158, 113),
        "R6": (470, 112),
    },
    "00780.png": {
        "R1": (228, 270),
        "R2": (210, 33),
        "R3": (157, 43),
        "R4": (488, 72),
        "R5": (320, 255),
        "R6": (551, 155),
    },
    "00769.png": {
        "R1": (532, 80),
        "R2": (455, 77),
        "R3": (384, 344),
        "R4": (260, 230),
        "R5": (330, 165),
        "R6": (270, 65),
    },
    "00740.png": {
        "R1": (285, 177),
        "R2": (160, 248),
        "R3": (284, 284),
        "R4": (74, 238),
        "R5": (416, 177),
        "R6": (208, 136),
    },
    "00708.png": {
        "R1": (250, 164),
        "R2": (464, 104),
        "R3": (136, 32),
        "R4": (327, 250),
        "R5": (423, 289),
        "R6": (190, 196),
    },
    "00777.png": {
        "R1": (256, 248),
        "R2": (370, 68),
        "R3": (64, 184),
        "R4": (81, 265),
        "R5": (426, 180),
        "R6": (145, 319),
    },
    "00724.png": {
        "R1": (43, 146),
        "R2": (512, 264),
        "R3": (259, 55),
        "R4": (496, 120),
        "R5": (305, 318),
        "R6": (88, 88),
    },
    "00718.png": {
        "R1": (365, 163),
        "R2": (528, 32),
        "R3": (91, 191),
        "R4": (200, 112),
        "R5": (536, 248),
        "R6": (343, 209),
    },
    "00772.png": {
        "R1": (471, 325),
        "R2": (345, 173),
        "R3": (154, 196),
        "R4": (88, 40),
        "R5": (304, 280),
        "R6": (245, 112),
    },
    "00696.png": {
        "R1": (443, 65),
        "R2": (56, 32),
        "R3": (320, 241),
        "R4": (479, 294),
        "R5": (340, 341),
        "R6": (367, 204),
    },
    "00744.png": {
        "R1": (350, 320),
        "R2": (440, 232),
        "R3": (240, 92),
        "R4": (304, 120),
        "R5": (526, 285),
        "R6": (467, 112),
    },
    "00756.png": {
        "R1": (360, 205),
        "R2": (463, 269),
        "R3": (237, 143),
        "R4": (332, 154),
        "R5": (287, 277),
        "R6": (502, 96),
    },
    "00698.png": {
        "R1": (264, 256),
        "R2": (554, 324),
        "R3": (553, 219),
        "R4": (72, 128),
        "R5": (456, 328),
        "R6": (279, 139),
    },
    "00751.png": {
        "R1": (65, 29),
        "R2": (145, 29),
        "R3": (319, 160),
        "R4": (176, 272),
        "R5": (376, 336),
        "R6": (464, 144),
    },
    "00760.png": {
        "R1": (110, 293),
        "R2": (352, 334),
        "R3": (387, 287),
        "R4": (534, 287),
        "R5": (528, 48),
        "R6": (97, 177),
    },
}

COLORES_MARCAS = {
    "R1": (255, 40, 40),
    "R2": (0, 255, 110),
    "R3": (255, 225, 0),
    "R4": (0, 220, 255),
    "R5": (255, 60, 230),
    "R6": (255, 255, 255),
}

# ============================================================
# FUNCIONES
# ============================================================

def guardar_csv(ruta, filas, columnas):
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columnas)
        writer.writeheader()
        writer.writerows(filas)


def obtener_parche(imagen, x, y, radio=RADIO):
    alto, ancho = imagen.shape[:2]

    if not (
        radio <= x < ancho - radio
        and radio <= y < alto - radio
    ):
        raise ValueError(
            f"Coordenada fuera del rango valido: ({x}, {y})"
        )

    return imagen[
        y - radio:y + radio + 1,
        x - radio:x + radio + 1,
        :
    ]


def rgb_a_lab(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    rgb = np.clip(rgb / 255.0, 0.0, 1.0)
    return rgb2lab(rgb.reshape(1, 1, 3))[0, 0]


def delta_e(rgb1, rgb2):
    lab1 = rgb_a_lab(rgb1)
    lab2 = rgb_a_lab(rgb2)

    resultado = deltaE_ciede2000(
        lab1.reshape(1, 1, 3),
        lab2.reshape(1, 1, 3)
    )

    return float(resultado[0, 0])


def analizar_parche(parche):
    pixeles = parche.reshape(-1, 3).astype(np.float64)

    media = np.mean(pixeles, axis=0)
    mediana = np.median(pixeles, axis=0)

    desviacion_canales = np.std(pixeles, axis=0)
    desviacion_promedio = float(
        np.mean(desviacion_canales)
    )

    desviacion_maxima = float(
        np.max(desviacion_canales)
    )

    diferencias = [
        delta_e(pixel, mediana)
        for pixel in pixeles
    ]

    deltae_medio = float(np.mean(diferencias))
    deltae_maximo = float(np.max(diferencias))

    advertencias = []

    if desviacion_promedio > UMBRAL_DESV_RGB:
        advertencias.append("VARIACION_RGB_ALTA")

    if deltae_medio > UMBRAL_DELTAE_INTERNO:
        advertencias.append("VARIACION_DELTAE_ALTA")

    if advertencias:
        estado = "REVISAR"
    else:
        estado = "ACEPTABLE_PROVISIONAL"

    return {
        "media_rgb": media,
        "mediana_rgb": mediana,
        "desv_rgb_promedio": desviacion_promedio,
        "desv_rgb_maxima": desviacion_maxima,
        "deltae_interno_medio": deltae_medio,
        "deltae_interno_maximo": deltae_maximo,
        "estado": estado,
        "advertencias": ";".join(advertencias),
    }


def dibujar_regiones(imagen_pil, regiones):
    salida = imagen_pil.convert("RGB").copy()
    draw = ImageDraw.Draw(salida)

    try:
        fuente = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        fuente = ImageFont.load_default()

    for nombre, (x, y) in regiones.items():
        color = COLORES_MARCAS[nombre]

        draw.ellipse(
            (x - 6, y - 6, x + 6, y + 6),
            outline=color,
            width=2
        )

        draw.line(
            (x - 11, y, x + 11, y),
            fill=color,
            width=2
        )

        draw.line(
            (x, y - 11, x, y + 11),
            fill=color,
            width=2
        )

        texto_x = min(x + 10, salida.width - 24)
        texto_y = max(y - 18, 0)

        draw.text(
            (texto_x, texto_y),
            nombre,
            fill=(0, 0, 0),
            font=fuente,
            stroke_width=1,
            stroke_fill=(255, 255, 255)
        )

    return salida


# ============================================================
# PROCESAMIENTO
# ============================================================

def main():
    print("=" * 76)
    print("CONSOLIDACION Y AUDITORIA DE REGIONES CROMATICAS - 15 IMAGENES")
    print("=" * 76)

    print(f"Imagenes configuradas: {len(REGIONES)}")
    print(f"Regiones por imagen: 6")
    print(f"Parche: {TAMANO_PARCHE} x {TAMANO_PARCHE}")
    print()

    filas_regiones = []
    filas_pares = []
    filas_resumen = []

    total_revisar = 0

    for indice, (archivo, regiones) in enumerate(
        REGIONES.items(), start=1
    ):
        ruta_imagen = CARPETA_GT / archivo

        if not ruta_imagen.exists():
            raise FileNotFoundError(
                f"No se encontro la imagen GT: {ruta_imagen}"
            )

        imagen_pil = Image.open(ruta_imagen).convert("RGB")
        imagen = np.asarray(imagen_pil)

        alto, ancho = imagen.shape[:2]

        resultados_imagen = {}
        filas_csv_individual = []

        for nombre, (x, y) in regiones.items():
            parche = obtener_parche(imagen, x, y)
            analisis = analizar_parche(parche)

            resultados_imagen[nombre] = analisis

            mediana = analisis["mediana_rgb"]
            media = analisis["media_rgb"]

            fila = {
                "imagen": archivo,
                "region": nombre,
                "x": x,
                "y": y,
                "radio": RADIO,
                "media_r": round(float(media[0]), 4),
                "media_g": round(float(media[1]), 4),
                "media_b": round(float(media[2]), 4),
                "mediana_r": round(float(mediana[0]), 4),
                "mediana_g": round(float(mediana[1]), 4),
                "mediana_b": round(float(mediana[2]), 4),
                "desv_rgb_promedio": round(
                    analisis["desv_rgb_promedio"], 4
                ),
                "desv_rgb_maxima": round(
                    analisis["desv_rgb_maxima"], 4
                ),
                "deltae_interno_medio": round(
                    analisis["deltae_interno_medio"], 4
                ),
                "deltae_interno_maximo": round(
                    analisis["deltae_interno_maximo"], 4
                ),
                "estado": analisis["estado"],
                "advertencias": analisis["advertencias"],
            }

            filas_regiones.append(fila)
            filas_csv_individual.append(fila)

        # Comparacion de los 15 pares posibles por imagen.
        nombres = list(regiones.keys())

        pares_similares = 0

        for i in range(len(nombres)):
            for j in range(i + 1, len(nombres)):
                r1 = nombres[i]
                r2 = nombres[j]

                rgb1 = resultados_imagen[r1]["mediana_rgb"]
                rgb2 = resultados_imagen[r2]["mediana_rgb"]

                diferencia = delta_e(rgb1, rgb2)

                similar = diferencia < UMBRAL_SIMILITUD

                if similar:
                    pares_similares += 1

                filas_pares.append({
                    "imagen": archivo,
                    "region_1": r1,
                    "region_2": r2,
                    "deltae00_gt": round(diferencia, 4),
                    "colores_similares": int(similar),
                })

        revisar = sum(
            1 for r in resultados_imagen.values()
            if r["estado"] == "REVISAR"
        )

        total_revisar += revisar

        filas_resumen.append({
            "imagen": archivo,
            "ancho": ancho,
            "alto": alto,
            "regiones": len(regiones),
            "regiones_aceptables_provisionales": (
                len(regiones) - revisar
            ),
            "regiones_revisar": revisar,
            "pares_similares_deltae_menor_5": pares_similares,
            "pares_totales": 15,
        })

        # CSV individual, compatible con columnas region,x,y,radio.
        ruta_csv = CARPETA_CSV / f"{Path(archivo).stem}_regiones.csv"

        guardar_csv(
            ruta_csv,
            filas_csv_individual,
            list(filas_csv_individual[0].keys())
        )

        imagen_marcada = dibujar_regiones(
            imagen_pil, regiones
        )

        ruta_marcada = (
            CARPETA_IMAGENES
            / f"{Path(archivo).stem}_regiones.png"
        )

        imagen_marcada.save(ruta_marcada)

        print(
            f"{indice:02d}/15 | {archivo:12s} | "
            f"Regiones=6 | Revisar={revisar} | "
            f"Pares similares={pares_similares}/15"
        )

    # ========================================================
    # ARCHIVOS GENERALES
    # ========================================================

    guardar_csv(
        CARPETA_SALIDA / "auditoria_90_regiones.csv",
        filas_regiones,
        list(filas_regiones[0].keys())
    )

    guardar_csv(
        CARPETA_SALIDA / "comparacion_225_pares.csv",
        filas_pares,
        list(filas_pares[0].keys())
    )

    guardar_csv(
        CARPETA_SALIDA / "resumen_15_imagenes.csv",
        filas_resumen,
        list(filas_resumen[0].keys())
    )

    print()
    print("=" * 76)
    print("CONSOLIDACION FINALIZADA")
    print("=" * 76)

    print(f"Imagenes procesadas: {len(REGIONES)}")
    print(f"Regiones evaluadas: {len(filas_regiones)}")
    print(f"Pares cromaticos: {len(filas_pares)}")
    print(f"Regiones que requieren revision: {total_revisar}")

    print()
    print("Carpeta de resultados:")
    print(CARPETA_SALIDA)

    print()
    print("Archivos principales:")
    print(" - auditoria_90_regiones.csv")
    print(" - comparacion_225_pares.csv")
    print(" - resumen_15_imagenes.csv")

    print()
    print("IMPORTANTE:")
    print("Los umbrales son exploratorios.")
    print("Una region aceptable no demuestra beneficio perceptual.")
    print("Los CSV e imagenes originales permanecen intactos.")


if __name__ == "__main__":
    main()
