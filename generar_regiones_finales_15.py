
from pathlib import Path
import csv
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.color import rgb2lab, deltaE_ciede2000


# ============================================================
# 1. CONFIGURACION
# ============================================================

BASE = Path(__file__).resolve().parent

CARPETA_GT = BASE / "dataset_lol_v2" / "Test" / "GT"

CARPETA_CONSOLIDADA = (
    BASE / "resultados_cromaticos"
    / "regiones_15_consolidadas"
)

ARCHIVO_AUDITORIA = (
    CARPETA_CONSOLIDADA / "auditoria_90_regiones.csv"
)

ARCHIVO_PROPUESTAS = (
    BASE / "resultados_cromaticos"
    / "optimizacion_10_regiones"
    / "propuestas_optimizacion_10.csv"
)

# Carpeta nueva: no sobrescribe resultados anteriores.
CARPETA_FINAL = (
    BASE / "resultados_cromaticos"
    / "regiones_finales_15"
)

CARPETA_CSV = CARPETA_FINAL / "regiones_csv"
CARPETA_IMAGENES = CARPETA_FINAL / "imagenes_marcadas"

RADIO = 3
UMBRAL_DESV_RGB = 18.0
UMBRAL_DELTAE_INTERNO = 10.0
DISTANCIA_MINIMA = 15.0

ORDEN_IMAGENES = [
    "00768.png",
    "00780.png",
    "00769.png",
    "00740.png",
    "00708.png",
    "00777.png",
    "00724.png",
    "00718.png",
    "00772.png",
    "00696.png",
    "00744.png",
    "00756.png",
    "00698.png",
    "00751.png",
    "00760.png",
]

REGIONES_PILOTO = {
    "R1": (360, 205),
    "R2": (463, 269),
    "R3": (237, 143),
    "R4": (332, 154),
    "R5": (287, 277),
    "R6": (502, 96),
}

# Aceptaciones visuales provisionales de la revision.
# Se incluyen solo estas diez propuestas.
COORDENADAS_APROBADAS = {
    ("00768.png", "R5"): (160, 114),
    ("00768.png", "R6"): (449, 130),
    ("00769.png", "R5"): (320, 172),
    ("00708.png", "R6"): (195, 192),
    ("00718.png", "R1"): (340, 170),
    ("00718.png", "R3"): (101, 219),
    ("00696.png", "R6"): (367, 234),
    ("00751.png", "R1"): (64, 31),
    ("00751.png", "R2"): (144, 30),
    ("00760.png", "R6"): (112, 188),
}

OBSERVACIONES = {
    ("00696.png", "R6"):
        "Cambio de cara de la mesa; interpretar como "
        "region clara lateral, no como superficie superior.",
    ("00718.png", "R1"):
        "Cercana al contorno del automovil.",
    ("00718.png", "R3"):
        "Verificar interpretacion como carroceria amarilla.",
    ("00751.png", "R1"):
        "Banderin pequeno; comprobar que el parche no "
        "incluya fondo.",
    ("00751.png", "R2"):
        "Banderin pequeno; comprobar que el parche no "
        "incluya fondo.",
    ("00760.png", "R6"):
        "Zona de red y estructuras; interpretar con cautela.",
}


# ============================================================
# 2. LECTURA Y ESCRITURA
# ============================================================

def leer_csv(ruta):
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontro el archivo:\n{ruta}"
        )

    with ruta.open(
        "r", encoding="utf-8-sig", newline=""
    ) as archivo:
        return list(csv.DictReader(archivo))


def guardar_csv(ruta, filas, columnas):
    with ruta.open(
        "w", encoding="utf-8-sig", newline=""
    ) as archivo:
        writer = csv.DictWriter(
            archivo, fieldnames=columnas
        )
        writer.writeheader()
        writer.writerows(filas)


def redondear(numero):
    return round(float(numero), 4)


# ============================================================
# 3. METRICAS CROMATICAS
# ============================================================

def calcular_metricas(imagen, x, y):
    alto, ancho = imagen.shape[:2]

    if not (
        RADIO <= x < ancho - RADIO
        and RADIO <= y < alto - RADIO
    ):
        raise ValueError(
            f"Coordenada fuera de limites: ({x}, {y})"
        )

    parche = imagen[
        y - RADIO:y + RADIO + 1,
        x - RADIO:x + RADIO + 1
    ]

    pixeles = parche.reshape(
        -1, 3
    ).astype(np.float64)

    media = np.mean(pixeles, axis=0)
    mediana = np.median(pixeles, axis=0)

    desviaciones = np.std(pixeles, axis=0)
    desviacion_promedio = float(
        np.mean(desviaciones)
    )

    rgb_pixeles = (
        pixeles / 255.0
    ).reshape(-1, 1, 3)

    rgb_mediana = (
        mediana / 255.0
    ).reshape(1, 1, 3)

    lab_pixeles = rgb2lab(rgb_pixeles)
    lab_mediana = rgb2lab(rgb_mediana)

    diferencias = deltaE_ciede2000(
        lab_pixeles,
        lab_mediana
    )

    deltae_medio = float(
        np.mean(diferencias)
    )

    cumple = (
        desviacion_promedio <= UMBRAL_DESV_RGB
        and deltae_medio <= UMBRAL_DELTAE_INTERNO
    )

    return {
        "media": media,
        "mediana": mediana,
        "desv_rgb": desviacion_promedio,
        "deltae_interno": deltae_medio,
        "cumple": cumple,
    }


def deltae_entre_regiones(rgb1, rgb2):
    lab1 = rgb2lab(
        (np.asarray(rgb1) / 255.0).reshape(1, 1, 3)
    )

    lab2 = rgb2lab(
        (np.asarray(rgb2) / 255.0).reshape(1, 1, 3)
    )

    return float(
        deltaE_ciede2000(lab1, lab2)[0, 0]
    )


# ============================================================
# 4. VALIDACION DE DATOS
# ============================================================

def preparar_coordenadas():
    auditoria = leer_csv(ARCHIVO_AUDITORIA)
    propuestas = leer_csv(ARCHIVO_PROPUESTAS)

    if len(auditoria) != 90:
        raise ValueError(
            "La auditoria debe contener 90 regiones."
        )

    if len(propuestas) != 10:
        raise ValueError(
            "El archivo de propuestas debe contener 10 filas."
        )

    originales = {}

    for fila in auditoria:
        clave = (fila["imagen"], fila["region"])

        if clave in originales:
            raise ValueError(
                f"Region duplicada: {clave}"
            )

        originales[clave] = (
            int(fila["x"]),
            int(fila["y"])
        )

    if len(originales) != 90:
        raise ValueError(
            "No se encontraron 90 regiones unicas."
        )

    esperadas = {
        (imagen, f"R{i}")
        for imagen in ORDEN_IMAGENES
        for i in range(1, 7)
    }

    if set(originales) != esperadas:
        raise ValueError(
            "Las regiones no coinciden con las "
            "15 imagenes esperadas."
        )

    propuestas_leidas = {}

    for fila in propuestas:
        clave = (fila["imagen"], fila["region"])

        if clave in propuestas_leidas:
            raise ValueError(
                f"Propuesta duplicada: {clave}"
            )

        if fila["estado"] != "PROPUESTA_CUMPLE":
            raise ValueError(
                f"Propuesta no apta: {clave}"
            )

        propuestas_leidas[clave] = (
            int(fila["x_propuesto"]),
            int(fila["y_propuesto"])
        )

    if propuestas_leidas != COORDENADAS_APROBADAS:
        raise ValueError(
            "Las propuestas del CSV no coinciden "
            "con las diez coordenadas revisadas."
        )

    # Verificacion especial de la imagen piloto.
    for region, coordenada in REGIONES_PILOTO.items():
        if originales[("00756.png", region)] != coordenada:
            raise ValueError(
                f"La region piloto {region} fue modificada."
            )

    # Comprobar tambien el CSV piloto, si existe.
    archivo_piloto = (
        BASE / "resultados_cromaticos"
        / "prueba_piloto"
        / "regiones_gt"
        / "00756_regiones_gt.csv"
    )

    if archivo_piloto.exists():
        filas_piloto = leer_csv(archivo_piloto)

        for fila in filas_piloto:
            region = fila["region"]

            if region not in REGIONES_PILOTO:
                raise ValueError(
                    f"Region piloto desconocida: {region}"
                )

            coordenada = (
                int(fila["x"]),
                int(fila["y"])
            )

            if coordenada != REGIONES_PILOTO[region]:
                raise ValueError(
                    f"El CSV piloto difiere en {region}."
                )

    finales = originales.copy()
    finales.update(propuestas_leidas)

    return originales, finales


# ============================================================
# 5. DIBUJAR IMAGENES
# ============================================================

def dibujar_regiones(imagen_pil, regiones):
    salida = imagen_pil.convert("RGB").copy()
    draw = ImageDraw.Draw(salida)

    try:
        fuente = ImageFont.truetype(
            "arial.ttf", 13
        )
    except OSError:
        fuente = ImageFont.load_default()

    colores = [
        (255, 50, 50),
        (0, 255, 100),
        (255, 225, 0),
        (0, 220, 255),
        (255, 50, 220),
        (255, 255, 255),
    ]

    for indice, (region, (x, y)) in enumerate(
        regiones.items()
    ):
        color = colores[indice]

        draw.rectangle(
            (
                x - RADIO,
                y - RADIO,
                x + RADIO,
                y + RADIO
            ),
            outline=color,
            width=2
        )

        draw.ellipse(
            (x - 5, y - 5, x + 5, y + 5),
            outline=color,
            width=2
        )

        draw.line(
            (x - 9, y, x + 9, y),
            fill=color,
            width=1
        )

        draw.line(
            (x, y - 9, x, y + 9),
            fill=color,
            width=1
        )

        draw.text(
            (
                min(x + 9, salida.width - 25),
                max(0, y - 19)
            ),
            region,
            fill=(255, 255, 255),
            font=fuente,
            stroke_width=2,
            stroke_fill=(0, 0, 0)
        )

    return salida


# ============================================================
# 6. PROCESAMIENTO PRINCIPAL
# ============================================================

def main():
    print("=" * 78)
    print("GENERACION Y AUDITORIA FINAL DE 90 REGIONES")
    print("=" * 78)

    originales, finales = preparar_coordenadas()

    # Validar primero todas las imagenes.
    for imagen in ORDEN_IMAGENES:
        if not (CARPETA_GT / imagen).is_file():
            raise FileNotFoundError(
                f"Falta imagen GT: {imagen}"
            )

    CARPETA_CSV.mkdir(
        parents=True, exist_ok=True
    )
    CARPETA_IMAGENES.mkdir(
        parents=True, exist_ok=True
    )

    filas_auditoria = []
    filas_resumen = []
    filas_pares = []
    filas_cambios = []

    total_alertas = 0
    total_solapamientos = 0

    for numero, archivo in enumerate(
        ORDEN_IMAGENES, start=1
    ):
        ruta_gt = CARPETA_GT / archivo

        imagen_pil = Image.open(
            ruta_gt
        ).convert("RGB")

        imagen_array = np.asarray(imagen_pil)

        regiones_imagen = {
            f"R{i}": finales[
                (archivo, f"R{i}")
            ]
            for i in range(1, 7)
        }

        metricas_imagen = {}
        filas_individuales = []

        alertas_imagen = 0
        solapamientos_imagen = 0

        for region, (x, y) in regiones_imagen.items():
            metricas = calcular_metricas(
                imagen_array, x, y
            )

            metricas_imagen[region] = metricas

            origen = originales[(archivo, region)]

            modificada = (
                (x, y) != origen
            )

            if not metricas["cumple"]:
                alertas_imagen += 1
                total_alertas += 1

            fila = {
                "imagen": archivo,
                "region": region,
                "x": x,
                "y": y,
                "radio": RADIO,
                "origen_x": origen[0],
                "origen_y": origen[1],
                "modificada": int(modificada),
                "media_r": redondear(
                    metricas["media"][0]
                ),
                "media_g": redondear(
                    metricas["media"][1]
                ),
                "media_b": redondear(
                    metricas["media"][2]
                ),
                "mediana_r": redondear(
                    metricas["mediana"][0]
                ),
                "mediana_g": redondear(
                    metricas["mediana"][1]
                ),
                "mediana_b": redondear(
                    metricas["mediana"][2]
                ),
                "desv_rgb_promedio": redondear(
                    metricas["desv_rgb"]
                ),
                "deltae_interno_medio": redondear(
                    metricas["deltae_interno"]
                ),
                "estado": (
                    "CUMPLE"
                    if metricas["cumple"]
                    else "REVISAR"
                ),
                "validacion_visual": (
                    "PROVISIONAL"
                    if modificada
                    else "SIN_CAMBIO"
                ),
                "observaciones": OBSERVACIONES.get(
                    (archivo, region), ""
                ),
            }

            filas_individuales.append(fila)
            filas_auditoria.append(fila)

            if modificada:
                filas_cambios.append({
                    "imagen": archivo,
                    "region": region,
                    "x_original": origen[0],
                    "y_original": origen[1],
                    "x_final": x,
                    "y_final": y,
                    "observaciones": OBSERVACIONES.get(
                        (archivo, region), ""
                    ),
                })

        nombres = list(regiones_imagen)

        pares_similares = 0

        for i in range(len(nombres)):
            for j in range(i + 1, len(nombres)):
                r1 = nombres[i]
                r2 = nombres[j]

                x1, y1 = regiones_imagen[r1]
                x2, y2 = regiones_imagen[r2]

                distancia = math.hypot(
                    x2 - x1, y2 - y1
                )

                if distancia < DISTANCIA_MINIMA:
                    solapamientos_imagen += 1
                    total_solapamientos += 1

                diferencia = deltae_entre_regiones(
                    metricas_imagen[r1]["mediana"],
                    metricas_imagen[r2]["mediana"]
                )

                if diferencia < 5.0:
                    pares_similares += 1

                filas_pares.append({
                    "imagen": archivo,
                    "region_1": r1,
                    "region_2": r2,
                    "distancia_centros": redondear(
                        distancia
                    ),
                    "deltae00_gt": redondear(
                        diferencia
                    ),
                    "colores_similares": int(
                        diferencia < 5.0
                    ),
                    "centros_demasiado_cercanos": int(
                        distancia < DISTANCIA_MINIMA
                    ),
                })

        guardar_csv(
            CARPETA_CSV
            / f"{Path(archivo).stem}_regiones_finales.csv",
            filas_individuales,
            list(filas_individuales[0])
        )

        imagen_marcada = dibujar_regiones(
            imagen_pil, regiones_imagen
        )

        imagen_marcada.save(
            CARPETA_IMAGENES
            / f"{Path(archivo).stem}_regiones_finales.png"
        )

        filas_resumen.append({
            "imagen": archivo,
            "regiones": 6,
            "regiones_cumplen": 6 - alertas_imagen,
            "regiones_revisar": alertas_imagen,
            "pares_similares_deltae_menor_5":
                pares_similares,
            "pares_centros_cercanos":
                solapamientos_imagen,
        })

        print(
            f"{numero:02d}/15 | {archivo:12s} | "
            f"Cumplen={6 - alertas_imagen}/6 | "
            f"Revisar={alertas_imagen} | "
            f"Pares similares={pares_similares}/15"
        )

    # ========================================================
    # 7. EXPORTACION GENERAL
    # ========================================================

    guardar_csv(
        CARPETA_FINAL / "auditoria_final_90.csv",
        filas_auditoria,
        list(filas_auditoria[0])
    )

    guardar_csv(
        CARPETA_FINAL / "resumen_final_15.csv",
        filas_resumen,
        list(filas_resumen[0])
    )

    guardar_csv(
        CARPETA_FINAL / "comparacion_final_225_pares.csv",
        filas_pares,
        list(filas_pares[0])
    )

    guardar_csv(
        CARPETA_FINAL / "registro_10_cambios.csv",
        filas_cambios,
        list(filas_cambios[0])
    )

    print()
    print("=" * 78)
    print("RESUMEN DE AUDITORIA FINAL")
    print("=" * 78)

    print(f"Imagenes: {len(ORDEN_IMAGENES)}")
    print(f"Regiones: {len(filas_auditoria)}")
    print(f"Pares evaluados: {len(filas_pares)}")
    print(f"Coordenadas modificadas: {len(filas_cambios)}")
    print(f"Regiones con advertencias: {total_alertas}")
    print(
        "Pares con centros demasiado cercanos:",
        total_solapamientos
    )

    print()
    print("Imagen piloto 00756.png: sin cambios.")
    print("Archivos originales: sin modificaciones.")

    print()
    print("Carpeta de salida:")
    print(CARPETA_FINAL)

    if total_alertas == 0 and total_solapamientos == 0:
        print()
        print(
            "RESULTADO: Todas las regiones cumplen "
            "los filtros numericos exploratorios."
        )
        print(
            "Pendiente: interpretacion cromatica "
            "y evaluacion experimental."
        )
    else:
        print()
        print(
            "ATENCION: Hay advertencias que deben "
            "revisarse antes del experimento."
        )


if __name__ == "__main__":
    main()
