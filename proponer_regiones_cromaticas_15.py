
from pathlib import Path
import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ==========================================================
# 1. CONFIGURACION
# ==========================================================

BASE = Path(__file__).resolve().parent

CARPETA_GT = (
    BASE / "dataset_lol_v2"
    / "Test"
    / "GT"
)

CARPETA_SALIDA = (
    BASE / "resultados_cromaticos"
    / "propuestas_regiones_15"
)

CARPETA_IMAGENES = (
    CARPETA_SALIDA / "imagenes_marcadas"
)

CARPETA_CSV = (
    CARPETA_SALIDA / "regiones_csv"
)

ARCHIVO_RESUMEN = (
    CARPETA_SALIDA / "resumen_regiones_15.csv"
)

ARCHIVO_SELECCION = (
    BASE / "seleccion_dataset"
    / "seleccion_15_definitiva.csv"
)

ARCHIVO_REGIONES_VALIDADAS = (
    BASE / "resultados_cromaticos"
    / "prueba_piloto"
    / "regiones_gt"
    / "00756_regiones_gt.csv"
)

IMAGEN_PILOTO = "00756.png"

RADIO = 3
NUM_REGIONES = 6

# Evitar seleccionar puntos demasiado cercanos
# a los bordes o entre ellos.
MARGEN_RELATIVO = 0.08
DISTANCIA_RELATIVA = 0.12

# Variabilidad maxima del parche en escala RGB.
# Se utiliza para priorizar zonas relativamente
# uniformes, no como criterio de validacion final.
UMBRAL_VARIABILIDAD = 28.0

# Muestreo de candidatos para evitar recorrer
# todos los pixeles de cada imagen.
PASO_MUESTREO = 8

# ==========================================================
# 2. FUNCIONES DE ARCHIVOS
# ==========================================================

def cargar_nombres_imagenes():
    if not ARCHIVO_SELECCION.is_file():
        raise FileNotFoundError(
            f"No se encontro:\n{ARCHIVO_SELECCION}"
        )

    nombres = []

    with open(
        ARCHIVO_SELECCION,
        newline="",
        encoding="utf-8-sig"
    ) as archivo:

        lector = csv.DictReader(archivo)

        if not lector.fieldnames:
            raise ValueError(
                "El CSV de seleccion esta vacio."
            )

        # Buscar una columna que contenga
        # nombres de archivos PNG.
        for fila in lector:
            encontrados = []

            for valor in fila.values():
                if valor is None:
                    continue

                texto = str(valor).strip()

                if texto.lower().endswith(".png"):
                    encontrados.append(
                        Path(texto).name
                    )

            if encontrados:
                nombres.append(encontrados[0])

    nombres = list(dict.fromkeys(nombres))

    if len(nombres) != 15:
        raise ValueError(
            f"Se esperaban 15 imagenes y se "
            f"encontraron {len(nombres)}.\n"
            "Revisa el CSV de seleccion."
        )

    return nombres


def cargar_imagen(ruta):
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontro:\n{ruta}"
        )

    return np.asarray(
        Image.open(ruta).convert("RGB"),
        dtype=np.uint8
    )


def cargar_regiones_validadas():
    if not ARCHIVO_REGIONES_VALIDADAS.is_file():
        raise FileNotFoundError(
            "No se encontro el CSV de las regiones "
            "validadas de 00756.png."
        )

    regiones = []

    with open(
        ARCHIVO_REGIONES_VALIDADAS,
        newline="",
        encoding="utf-8-sig"
    ) as archivo:

        lector = csv.DictReader(archivo)

        for fila in lector:
            regiones.append({
                "region": fila["region"],
                "x": int(fila["x"]),
                "y": int(fila["y"]),
                "radio": int(fila["radio"]),
                "origen": "validada_previamente"
            })

    if len(regiones) != NUM_REGIONES:
        raise ValueError(
            "La imagen piloto debe contener "
            "exactamente 6 regiones."
        )

    return regiones


# ==========================================================
# 3. ANALISIS CROMATICO
# ==========================================================

def obtener_parche(imagen, x, y, radio):
    return imagen[
        y - radio:y + radio + 1,
        x - radio:x + radio + 1
    ].astype(np.float64)


def caracteristicas_parche(imagen, x, y, radio):
    parche = obtener_parche(
        imagen, x, y, radio
    )

    pixeles = parche.reshape(-1, 3)

    mediana = np.median(
        pixeles,
        axis=0
    )

    media = np.mean(
        pixeles,
        axis=0
    )

    # Variabilidad media respecto de la mediana.
    variabilidad = float(
        np.mean(
            np.linalg.norm(
                pixeles - mediana,
                axis=1
            )
        )
    )

    r, g, b = mediana

    maximo = max(r, g, b)
    minimo = min(r, g, b)

    diferencia = maximo - minimo

    luminosidad = (
        0.2126 * r
        + 0.7152 * g
        + 0.0722 * b
    )

    return {
        "mediana": mediana,
        "media": media,
        "variabilidad": variabilidad,
        "diferencia_rgb": diferencia,
        "luminosidad": luminosidad
    }


def clasificar_color(rgb):
    r, g, b = [float(v) for v in rgb]

    maximo = max(r, g, b)
    minimo = min(r, g, b)

    # Clasificacion orientativa, no semantica.
    if maximo - minimo < 22:
        return "grisaceo"

    if r > g * 1.18 and r > b * 1.18:
        return "rojizo"

    if g > r * 1.12 and g > b * 1.10:
        return "verdoso"

    if (
        r > b * 1.20
        and g > b * 1.15
        and abs(r - g) < 85
    ):
        return "amarillento"

    if b > r * 1.15 and b > g * 1.10:
        return "azulado"

    return "mixto"


# ==========================================================
# 4. GENERAR CANDIDATOS
# ==========================================================

def generar_candidatos(imagen):
    alto, ancho = imagen.shape[:2]

    margen_x = max(
        RADIO + 1,
        int(ancho * MARGEN_RELATIVO)
    )

    margen_y = max(
        RADIO + 1,
        int(alto * MARGEN_RELATIVO)
    )

    candidatos = []

    for y in range(
        margen_y,
        alto - margen_y,
        PASO_MUESTREO
    ):

        for x in range(
            margen_x,
            ancho - margen_x,
            PASO_MUESTREO
        ):

            datos = caracteristicas_parche(
                imagen, x, y, RADIO
            )

            if (
                datos["variabilidad"]
                > UMBRAL_VARIABILIDAD
            ):
                continue

            categoria = clasificar_color(
                datos["mediana"]
            )

            # Priorizar uniformidad y cierta
            # presencia de diferencia cromatica.
            puntuacion = (
                datos["diferencia_rgb"] * 0.35
                - datos["variabilidad"] * 1.5
            )

            candidatos.append({
                "x": x,
                "y": y,
                "categoria": categoria,
                "puntuacion": float(puntuacion),
                **datos
            })

    candidatos.sort(
        key=lambda c: c["puntuacion"],
        reverse=True
    )

    return candidatos


def distancia_espacial(a, b):
    return float(
        np.hypot(
            a["x"] - b["x"],
            a["y"] - b["y"]
        )
    )


def distancia_color(a, b):
    return float(
        np.linalg.norm(
            a["mediana"] - b["mediana"]
        )
    )


def seleccionar_regiones(imagen):
    alto, ancho = imagen.shape[:2]

    candidatos = generar_candidatos(imagen)

    if len(candidatos) < NUM_REGIONES:
        raise ValueError(
            "No hay suficientes candidatos "
            "para esta imagen."
        )

    distancia_minima = (
        min(ancho, alto)
        * DISTANCIA_RELATIVA
    )

    seleccionados = []

    categorias_usadas = set()

    # Primera pasada: favorecer categorias
    # cromaticas distintas.
    for candidato in candidatos:

        if len(seleccionados) >= NUM_REGIONES:
            break

        if (
            candidato["categoria"]
            in categorias_usadas
        ):
            continue

        if any(
            distancia_espacial(
                candidato, anterior
            ) < distancia_minima
            for anterior in seleccionados
        ):
            continue

        seleccionados.append(candidato)

        categorias_usadas.add(
            candidato["categoria"]
        )

    # Segunda pasada: completar regiones,
    # favoreciendo separacion espacial y cromatica.
    while len(seleccionados) < NUM_REGIONES:

        mejor = None
        mejor_puntuacion = -float("inf")

        for candidato in candidatos:

            if any(
                candidato["x"] == anterior["x"]
                and candidato["y"] == anterior["y"]
                for anterior in seleccionados
            ):
                continue

            if any(
                distancia_espacial(
                    candidato, anterior
                ) < distancia_minima
                for anterior in seleccionados
            ):
                continue

            diferencia_minima = min(
                distancia_color(
                    candidato, anterior
                )
                for anterior in seleccionados
            )

            puntuacion = (
                candidato["puntuacion"]
                + diferencia_minima * 0.8
            )

            if puntuacion > mejor_puntuacion:
                mejor_puntuacion = puntuacion
                mejor = candidato

        if mejor is None:
            raise ValueError(
                "No fue posible seleccionar "
                "seis regiones separadas."
            )

        seleccionados.append(mejor)

    regiones = []

    for numero, candidato in enumerate(
        seleccionados,
        start=1
    ):

        regiones.append({
            "region": f"R{numero}",
            "x": candidato["x"],
            "y": candidato["y"],
            "radio": RADIO,
            "origen": "propuesta_automatica"
        })

    return regiones


# ==========================================================
# 5. DIBUJAR REGIONES
# ==========================================================

def dibujar_regiones(imagen, regiones):
    salida = Image.fromarray(
        imagen.copy()
    ).convert("RGB")

    dibujo = ImageDraw.Draw(salida)

    alto, ancho = imagen.shape[:2]

    escala = max(
        1,
        int(min(ancho, alto) / 250)
    )

    radio_marca = 7 * escala

    colores = [
        "#FF3030",
        "#00FF66",
        "#FFD700",
        "#00D9FF",
        "#FF66FF",
        "#FFFFFF"
    ]

    fuente = ImageFont.load_default()

    for indice, region in enumerate(regiones):
        x = region["x"]
        y = region["y"]

        color = colores[
            indice % len(colores)
        ]

        dibujo.ellipse(
            [
                x - radio_marca,
                y - radio_marca,
                x + radio_marca,
                y + radio_marca
            ],
            outline=color,
            width=3
        )

        dibujo.line(
            [
                x - radio_marca - 4, y,
                x + radio_marca + 4, y
            ],
            fill=color,
            width=2
        )

        dibujo.line(
            [
                x, y - radio_marca - 4,
                x, y + radio_marca + 4
            ],
            fill=color,
            width=2
        )

        texto = region["region"]

        posicion_texto = (
            min(x + radio_marca + 5, ancho - 25),
            max(0, y - radio_marca - 12)
        )

        dibujo.text(
            posicion_texto,
            texto,
            fill=color,
            font=fuente,
            stroke_width=2,
            stroke_fill="black"
        )

    return salida


# ==========================================================
# 6. GUARDAR REGIONES
# ==========================================================

def guardar_regiones_csv(ruta, regiones, imagen):
    filas = []

    for region in regiones:

        datos = caracteristicas_parche(
            imagen,
            region["x"],
            region["y"],
            region["radio"]
        )

        mediana = datos["mediana"]

        filas.append({
            "region": region["region"],
            "x": region["x"],
            "y": region["y"],
            "radio": region["radio"],
            "categoria": clasificar_color(
                mediana
            ),
            "variabilidad": round(
                datos["variabilidad"], 4
            ),
            "mediana_r": round(
                float(mediana[0]), 2
            ),
            "mediana_g": round(
                float(mediana[1]), 2
            ),
            "mediana_b": round(
                float(mediana[2]), 2
            ),
            "origen": region["origen"]
        })

    with open(
        ruta,
        "w",
        newline="",
        encoding="utf-8"
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=[
                "region",
                "x",
                "y",
                "radio",
                "categoria",
                "variabilidad",
                "mediana_r",
                "mediana_g",
                "mediana_b",
                "origen"
            ]
        )

        escritor.writeheader()
        escritor.writerows(filas)

    return filas


# ==========================================================
# 7. PROCESAMIENTO PRINCIPAL
# ==========================================================

def main():
    CARPETA_IMAGENES.mkdir(
        parents=True,
        exist_ok=True
    )

    CARPETA_CSV.mkdir(
        parents=True,
        exist_ok=True
    )

    nombres = cargar_nombres_imagenes()

    # La imagen piloto debe incluirse en el
    # conjunto de 15 imagenes.
    if IMAGEN_PILOTO not in nombres:
        raise ValueError(
            "00756.png no aparece en la "
            "seleccion definitiva."
        )

    resumen = []

    print("=" * 70)
    print("PROPUESTA DE REGIONES CROMATICAS - 15 IMAGENES")
    print("=" * 70)

    print("Imagenes seleccionadas:", len(nombres))
    print("Regiones por imagen:", NUM_REGIONES)

    for numero, nombre in enumerate(
        nombres,
        start=1
    ):

        imagen = cargar_imagen(
            CARPETA_GT / nombre
        )

        alto, ancho = imagen.shape[:2]

        if nombre == IMAGEN_PILOTO:
            regiones = cargar_regiones_validadas()
            estado = "conservada"

        else:
            regiones = seleccionar_regiones(
                imagen
            )
            estado = "propuesta"

        marcada = dibujar_regiones(
            imagen,
            regiones
        )

        nombre_base = Path(nombre).stem

        ruta_imagen = (
            CARPETA_IMAGENES
            / f"{nombre_base}_regiones.png"
        )

        ruta_csv = (
            CARPETA_CSV
            / f"{nombre_base}_regiones.csv"
        )

        marcada.save(ruta_imagen)

        filas_regiones = guardar_regiones_csv(
            ruta_csv,
            regiones,
            imagen
        )

        categorias = [
            fila["categoria"]
            for fila in filas_regiones
        ]

        variabilidad_media = float(
            np.mean([
                fila["variabilidad"]
                for fila in filas_regiones
            ])
        )

        resumen.append({
            "imagen": nombre,
            "ancho": ancho,
            "alto": alto,
            "regiones": len(regiones),
            "categorias_distintas": len(
                set(categorias)
            ),
            "variabilidad_media": round(
                variabilidad_media, 4
            ),
            "estado": estado
        })

        print(
            f"{numero:02d}/15 | "
            f"{nombre:12s} | "
            f"{ancho}x{alto} | "
            f"Regiones={len(regiones)} | "
            f"Categorias={len(set(categorias))} | "
            f"{estado}"
        )

    with open(
        ARCHIVO_RESUMEN,
        "w",
        newline="",
        encoding="utf-8"
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=[
                "imagen",
                "ancho",
                "alto",
                "regiones",
                "categorias_distintas",
                "variabilidad_media",
                "estado"
            ]
        )

        escritor.writeheader()
        escritor.writerows(resumen)

    print("\n" + "=" * 70)
    print("PROCESAMIENTO FINALIZADO")
    print("=" * 70)

    print("Imagenes procesadas:", len(resumen))
    print(
        "Regiones totales:",
        sum(fila["regiones"] for fila in resumen)
    )

    print("\nImagenes marcadas:")
    print(CARPETA_IMAGENES)

    print("\nArchivos CSV:")
    print(CARPETA_CSV)

    print("\nResumen:")
    print(ARCHIVO_RESUMEN)

    print(
        "\nIMPORTANTE: Las regiones automaticas "
        "son propuestas y deben revisarse "
        "visualmente antes de la evaluacion."
    )

    print(
        "Las seis regiones previamente validadas "
        "de 00756.png se conservaron."
    )


if __name__ == "__main__":
    main()
