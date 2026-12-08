
from pathlib import Path
import csv
import hashlib

import numpy as np
from PIL import Image

# ==========================================
# 1. CONFIGURACION
# ==========================================

BASE = Path(__file__).resolve().parent

INPUT = BASE / "dataset_lol_v2" / "Test" / "Input"
GT = BASE / "dataset_lol_v2" / "Test" / "GT"

SALIDA = BASE / "seleccion_dataset"
SALIDA.mkdir(exist_ok=True)

NUM_SELECCION = 15

# Miniaturas para analizar similitudes
TAM_SIMILITUD = (64, 64)

# Miniaturas para medir caracteristicas
TAM_ANALISIS = (256, 256)

# Umbral inicial de similitud visual.
# Es exploratorio, no un criterio validado.
UMBRAL_SIMILITUD = 0.035


# ==========================================
# 2. FUNCIONES
# ==========================================

def cargar_rgb(ruta, tamano):
    with Image.open(ruta) as imagen:
        imagen = imagen.convert("RGB")
        imagen = imagen.resize(
            tamano,
            Image.Resampling.BILINEAR
        )
        return np.asarray(
            imagen,
            dtype=np.float32
        ) / 255.0


def calcular_caracteristicas(ruta_input, ruta_gt):

    baja = cargar_rgb(ruta_input, TAM_ANALISIS)
    referencia = cargar_rgb(ruta_gt, TAM_ANALISIS)

    # Brillo aproximado sRGB
    luminancia = (
        0.2126 * baja[:, :, 0] +
        0.7152 * baja[:, :, 1] +
        0.0722 * baja[:, :, 2]
    )

    brillo = float(np.mean(luminancia))

    # Saturacion aproximada de referencia
    maximo = referencia.max(axis=2)
    minimo = referencia.min(axis=2)

    saturacion = np.where(
        maximo > 0,
        (maximo - minimo) /
        np.maximum(maximo, 1e-6),
        0.0
    )

    diversidad = float(np.mean(saturacion))

    # Variacion espacial de brillo
    contraste = float(np.std(luminancia))

    # Miniatura para similitud visual
    miniatura = cargar_rgb(
        ruta_gt,
        TAM_SIMILITUD
    )

    return brillo, diversidad, contraste, miniatura


def distancia_visual(a, b):
    """
    Distancia media RGB entre miniaturas.
    Valores pequeños indican imágenes parecidas,
    pero no garantizan que sean la misma escena.
    """
    return float(np.mean(np.abs(a - b)))


def normalizar(valores):
    valores = np.asarray(valores, dtype=np.float64)

    minimo = valores.min()
    maximo = valores.max()

    if maximo - minimo < 1e-12:
        return np.zeros_like(valores)

    return (valores - minimo) / (maximo - minimo)


# ==========================================
# 3. VERIFICAR DATASET
# ==========================================

if not INPUT.is_dir() or not GT.is_dir():
    raise FileNotFoundError(
        "No se encontraron las carpetas Test/Input y Test/GT."
    )

nombres_input = {
    p.name for p in INPUT.glob("*.png")
}

nombres_gt = {
    p.name for p in GT.glob("*.png")
}

nombres = sorted(nombres_input & nombres_gt)

print("=" * 55)
print("ANALISIS DEL DATASET LOL-V2-REAL")
print("=" * 55)

print(f"\nImagenes Input: {len(nombres_input)}")
print(f"Imagenes GT: {len(nombres_gt)}")
print(f"Parejas coincidentes: {len(nombres)}")

if len(nombres) < NUM_SELECCION:
    raise ValueError(
        "No hay suficientes parejas para seleccionar 15."
    )

if nombres_input != nombres_gt:
    print("\nADVERTENCIA: existen archivos sin pareja.")

# ==========================================
# 4. ANALIZAR LAS IMAGENES
# ==========================================

registros = []
miniaturas = []

for indice, nombre in enumerate(nombres, start=1):

    brillo, diversidad, contraste, miniatura = (
        calcular_caracteristicas(
            INPUT / nombre,
            GT / nombre
        )
    )

    registros.append({
        "archivo": nombre,
        "brillo_input": brillo,
        "saturacion_gt": diversidad,
        "contraste_input": contraste
    })

    miniaturas.append(miniatura)

    print(
        f"[{indice:03d}/{len(nombres):03d}] "
        f"{nombre} analizada"
    )

# ==========================================
# 5. CALCULAR PUNTUACIONES
# ==========================================

brillos = normalizar([
    r["brillo_input"] for r in registros
])

saturaciones = normalizar([
    r["saturacion_gt"] for r in registros
])

contrastes = normalizar([
    r["contraste_input"] for r in registros
])

# Puntuación descriptiva inicial.
# No representa calidad ni mejora del prototipo.
puntuaciones = (
    0.35 * (1.0 - brillos) +
    0.40 * saturaciones +
    0.25 * contrastes
)

for i, registro in enumerate(registros):
    registro["puntuacion_exploratoria"] = float(
        puntuaciones[i]
    )

# ==========================================
# 6. PROPONER 15 IMAGENES
# ==========================================

orden = sorted(
    range(len(registros)),
    key=lambda i: (-puntuaciones[i], nombres[i])
)

seleccionados = []
pendientes_revision = []

for indice in orden:

    if len(seleccionados) >= NUM_SELECCION:
        break

    # Evitar imágenes muy similares a las
    # seleccionadas previamente.
    if seleccionados:
        distancia_minima = min(
            distancia_visual(
                miniaturas[indice],
                miniaturas[j]
            )
            for j in seleccionados
        )
    else:
        distancia_minima = 1.0

    if distancia_minima < UMBRAL_SIMILITUD:
        pendientes_revision.append(indice)
        continue

    seleccionados.append(indice)

# Si el filtro es demasiado estricto, completar
# la propuesta y marcar esos casos para revisión.
if len(seleccionados) < NUM_SELECCION:
    for indice in orden:
        if indice not in seleccionados:
            seleccionados.append(indice)
        if len(seleccionados) == NUM_SELECCION:
            break

# ==========================================
# 7. GUARDAR RESULTADOS
# ==========================================

ruta_analisis = SALIDA / "analisis_100_imagenes.csv"

with open(
    ruta_analisis,
    "w",
    newline="",
    encoding="utf-8-sig"
) as archivo:

    escritor = csv.DictWriter(
        archivo,
        fieldnames=list(registros[0].keys())
    )

    escritor.writeheader()
    escritor.writerows(registros)


ruta_seleccion = SALIDA / "propuesta_15_imagenes.csv"

with open(
    ruta_seleccion,
    "w",
    newline="",
    encoding="utf-8-sig"
) as archivo:

    escritor = csv.writer(archivo)

    escritor.writerow([
        "orden",
        "archivo",
        "brillo_input",
        "saturacion_gt",
        "contraste_input",
        "puntuacion_exploratoria",
        "estado"
    ])

    for posicion, indice in enumerate(
        seleccionados,
        start=1
    ):
        registro = registros[indice]

        escritor.writerow([
            posicion,
            registro["archivo"],
            round(registro["brillo_input"], 6),
            round(registro["saturacion_gt"], 6),
            round(registro["contraste_input"], 6),
            round(
                registro["puntuacion_exploratoria"],
                6
            ),
            "PENDIENTE DE REVISION"
        ])

# ==========================================
# 8. MOSTRAR RESULTADOS
# ==========================================

print("\n" + "=" * 55)
print("PROPUESTA DE 15 IMAGENES")
print("=" * 55)

for posicion, indice in enumerate(
    seleccionados,
    start=1
):
    registro = registros[indice]

    print(
        f"{posicion:02d}. {registro['archivo']} "
        f"| puntuacion: "
        f"{registro['puntuacion_exploratoria']:.4f}"
    )

print("\nARCHIVOS GENERADOS")
print("-" * 40)
print(ruta_analisis)
print(ruta_seleccion)

print("\nIMPORTANTE:")
print("Esta es una propuesta automatica exploratoria.")
print("La similitud visual debe revisarse antes de")
print("confirmar las 15 escenas definitivas.")

print("\nPROCESAMIENTO COMPLETADO")

# ==========================================
# 9. DETECCION ADICIONAL DE SIMILITUDES
# ==========================================

import cv2

print("\n" + "=" * 55)
print("ANALISIS ADICIONAL DE ESCENAS SIMILARES")
print("=" * 55)

# ORB permite detectar puntos visuales que pueden
# coincidir entre fotografias de una misma escena.
orb = cv2.ORB_create(nfeatures=1000)

def extraer_descriptores(ruta):
    imagen = cv2.imread(str(ruta))

    if imagen is None:
        return None

    gris = cv2.cvtColor(
        imagen,
        cv2.COLOR_BGR2GRAY
    )

    gris = cv2.resize(
        gris,
        (512, 512),
        interpolation=cv2.INTER_AREA
    )

    gris = cv2.equalizeHist(gris)

    _, descriptores = orb.detectAndCompute(
        gris,
        None
    )

    return descriptores


def calcular_coincidencias(desc1, desc2):
    if desc1 is None or desc2 is None:
        return 0, 0.0

    comparador = cv2.BFMatcher(
        cv2.NORM_HAMMING
    )

    pares = comparador.knnMatch(
        desc1,
        desc2,
        k=2
    )

    coincidencias = []

    for par in pares:
        if len(par) == 2:
            primero, segundo = par

            if primero.distance < 0.75 * segundo.distance:
                coincidencias.append(primero)

    cantidad = len(coincidencias)

    proporcion = cantidad / max(
        1,
        min(len(desc1), len(desc2))
    )

    return cantidad, proporcion


# Extraer descriptores de las 100 referencias GT
descriptores = {}

for nombre in nombres:
    descriptores[nombre] = extraer_descriptores(
        GT / nombre
    )

# Comparar cada una de las 15 propuestas
# con las 100 imagenes del dataset.
comparaciones = []

for indice in seleccionados:

    imagen_base = nombres[indice]

    for otra_imagen in nombres:

        if imagen_base == otra_imagen:
            continue

        cantidad, proporcion = calcular_coincidencias(
            descriptores[imagen_base],
            descriptores[otra_imagen]
        )

        comparaciones.append({
            "imagen_seleccionada": imagen_base,
            "imagen_comparada": otra_imagen,
            "coincidencias_orb": cantidad,
            "proporcion_orb": round(proporcion, 6),
            "distancia_rgb": round(
                distancia_visual(
                    miniaturas[indice],
                    miniaturas[nombres.index(otra_imagen)]
                ),
                6
            )
        })

# Ordenar para mostrar primero las mayores
# coincidencias ORB.
comparaciones.sort(
    key=lambda x: (
        -x["coincidencias_orb"],
        -x["proporcion_orb"]
    )
)

ruta_similitudes = (
    SALIDA / "comparacion_escenas_similares.csv"
)

with open(
    ruta_similitudes,
    "w",
    newline="",
    encoding="utf-8-sig"
) as archivo:

    escritor = csv.DictWriter(
        archivo,
        fieldnames=list(comparaciones[0].keys())
    )

    escritor.writeheader()
    escritor.writerows(comparaciones)

# Mostrar las cinco coincidencias mas altas
# para cada imagen seleccionada.
print("\nPOSIBLES ESCENAS SIMILARES\n")

for indice in seleccionados:

    imagen_base = nombres[indice]

    resultados = [
        r for r in comparaciones
        if r["imagen_seleccionada"] == imagen_base
    ]

    resultados = resultados[:5]

    print(f"\nImagen: {imagen_base}")

    for resultado in resultados:
        print(
            f"  {resultado['imagen_comparada']} "
            f"| ORB: {resultado['coincidencias_orb']} "
            f"| Proporcion: {resultado['proporcion_orb']:.4f}"
        )

print("\n" + "=" * 55)
print("ANALISIS DE SIMILITUDES FINALIZADO")
print("=" * 55)

print(f"\nArchivo generado:\n{ruta_similitudes}")

print(
    "\nNOTA: Las coincidencias ORB son indicios "
    "de similitud, no una confirmacion automatica "
    "de que dos imagenes sean duplicadas."
)
