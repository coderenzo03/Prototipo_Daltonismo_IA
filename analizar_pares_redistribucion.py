
from pathlib import Path
from collections import defaultdict
import csv

import numpy as np

# ==========================================================
# 1. CONFIGURACION
# ==========================================================

BASE = Path(__file__).resolve().parent

CARPETA = (
    BASE / "resultados_cromaticos"
    / "prueba_piloto"
    / "regiones_gt"
    / "redistribucion_controlada"
)

ARCHIVO_ENTRADA = (
    CARPETA / "00756_redistribucion_pares.csv"
)

ARCHIVO_RESUMEN = (
    CARPETA / "00756_analisis_consistencia.csv"
)

ARCHIVO_EXTREMOS = (
    CARPETA / "00756_pares_extremos.csv"
)

ARCHIVO_REGIONES = (
    CARPETA / "00756_impacto_por_region.csv"
)

ARCHIVO_COMPARACION = (
    CARPETA / "00756_comparacion_candidatas.csv"
)

# Una diferencia absoluta menor o igual a esta
# tolerancia se clasifica como "sin cambio".
TOLERANCIA = 0.0001

# Matrices candidatas seleccionadas provisionalmente.
CANDIDATAS = {
    "protanopia": [
        "controlada_positiva",
        "controlada_opuesta"
    ],
    "deuteranopia": [
        "redistribucion_simple",
        "redistribucion_suave"
    ]
}

# ==========================================================
# 2. CARGAR CSV
# ==========================================================

def cargar_resultados():
    if not ARCHIVO_ENTRADA.is_file():
        raise FileNotFoundError(
            f"No se encontro el archivo:\n{ARCHIVO_ENTRADA}"
        )

    filas = []

    with open(
        ARCHIVO_ENTRADA,
        newline="",
        encoding="utf-8-sig"
    ) as archivo:

        lector = csv.DictReader(archivo)

        columnas_necesarias = {
            "imagen",
            "tipo",
            "matriz",
            "metodo",
            "region_a",
            "region_b",
            "delta_e_antes",
            "delta_e_despues",
            "cambio"
        }

        if not columnas_necesarias.issubset(
            set(lector.fieldnames or [])
        ):
            raise ValueError(
                "El CSV no contiene todas las "
                "columnas necesarias."
            )

        for fila in lector:
            filas.append({
                "imagen": fila["imagen"],
                "tipo": fila["tipo"],
                "matriz": fila["matriz"],
                "metodo": fila["metodo"],
                "region_a": fila["region_a"],
                "region_b": fila["region_b"],
                "delta_e_antes": float(
                    fila["delta_e_antes"]
                ),
                "delta_e_despues": float(
                    fila["delta_e_despues"]
                ),
                "cambio": float(
                    fila["cambio"]
                )
            })

    if len(filas) != 360:
        raise ValueError(
            f"Se esperaban 360 filas y se encontraron "
            f"{len(filas)}."
        )

    return filas


# ==========================================================
# 3. FUNCIONES AUXILIARES
# ==========================================================

def clasificar_cambio(cambio):
    if cambio > TOLERANCIA:
        return "aumenta"

    if cambio < -TOLERANCIA:
        return "disminuye"

    return "sin_cambio"


def guardar_csv(ruta, filas, columnas):
    with open(
        ruta,
        "w",
        newline="",
        encoding="utf-8"
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=columnas
        )

        escritor.writeheader()
        escritor.writerows(filas)


def redondear(valor):
    return round(float(valor), 4)


# ==========================================================
# 4. AGRUPAR RESULTADOS
# ==========================================================

filas = cargar_resultados()

grupos = defaultdict(list)

for fila in filas:
    clave = (
        fila["tipo"],
        fila["matriz"],
        fila["metodo"]
    )

    grupos[clave].append(fila)

resumenes = []
extremos = []
impacto_regiones = []

print("=" * 76)
print("ANALISIS DE CONSISTENCIA DE REDISTRIBUCION CROMATICA")
print("=" * 76)

print("Archivo:", ARCHIVO_ENTRADA.name)
print("Registros cargados:", len(filas))
print("Combinaciones:", len(grupos))

# ==========================================================
# 5. ANALIZAR CONSISTENCIA DE CADA MATRIZ
# ==========================================================

for clave in sorted(grupos):

    tipo, matriz, metodo = clave
    datos = grupos[clave]

    if len(datos) != 15:
        raise ValueError(
            f"La combinacion {clave} tiene "
            f"{len(datos)} pares en lugar de 15."
        )

    cambios = np.array(
        [fila["cambio"] for fila in datos],
        dtype=np.float64
    )

    aumentan = int(
        np.sum(cambios > TOLERANCIA)
    )

    disminuyen = int(
        np.sum(cambios < -TOLERANCIA)
    )

    iguales = len(cambios) - aumentan - disminuyen

    cambios_positivos = cambios[
        cambios > TOLERANCIA
    ]

    cambios_negativos = cambios[
        cambios < -TOLERANCIA
    ]

    suma_positiva = float(
        np.sum(cambios_positivos)
    )

    suma_negativa = float(
        np.sum(cambios_negativos)
    )

    # Indica cuanto de la suma de mejoras
    # procede del par con mayor aumento.
    concentracion = (
        float(np.max(cambios_positivos))
        / suma_positiva * 100.0
        if len(cambios_positivos) > 0
        else 0.0
    )

    resumenes.append({
        "tipo": tipo,
        "matriz": matriz,
        "metodo": metodo,
        "pares": len(datos),
        "cambio_promedio": redondear(
            np.mean(cambios)
        ),
        "cambio_mediano": redondear(
            np.median(cambios)
        ),
        "desviacion_cambios": redondear(
            np.std(cambios)
        ),
        "aumentan": aumentan,
        "disminuyen": disminuyen,
        "sin_cambio": iguales,
        "mejor_cambio": redondear(
            np.max(cambios)
        ),
        "peor_cambio": redondear(
            np.min(cambios)
        ),
        "suma_mejoras": redondear(
            suma_positiva
        ),
        "suma_perdidas": redondear(
            suma_negativa
        ),
        "concentracion_mejor_par_pct": redondear(
            concentracion
        )
    })

    # Identificar los tres pares que mas aumentan
    # y los tres que mas disminuyen.
    ordenados_mejor = sorted(
        datos,
        key=lambda x: x["cambio"],
        reverse=True
    )

    ordenados_peor = sorted(
        datos,
        key=lambda x: x["cambio"]
    )

    for posicion, fila in enumerate(
        ordenados_mejor[:3],
        start=1
    ):
        extremos.append({
            "tipo": tipo,
            "matriz": matriz,
            "metodo": metodo,
            "categoria": "mayores_cambios",
            "posicion": posicion,
            "region_a": fila["region_a"],
            "region_b": fila["region_b"],
            "delta_e_antes": redondear(
                fila["delta_e_antes"]
            ),
            "delta_e_despues": redondear(
                fila["delta_e_despues"]
            ),
            "cambio": redondear(
                fila["cambio"]
            ),
            "clasificacion": clasificar_cambio(
                fila["cambio"]
            )
        })

    for posicion, fila in enumerate(
        ordenados_peor[:3],
        start=1
    ):
        extremos.append({
            "tipo": tipo,
            "matriz": matriz,
            "metodo": metodo,
            "categoria": "menores_cambios",
            "posicion": posicion,
            "region_a": fila["region_a"],
            "region_b": fila["region_b"],
            "delta_e_antes": redondear(
                fila["delta_e_antes"]
            ),
            "delta_e_despues": redondear(
                fila["delta_e_despues"]
            ),
            "cambio": redondear(
                fila["cambio"]
            ),
            "clasificacion": clasificar_cambio(
                fila["cambio"]
            )
        })

    # Analisis por region:
    # cada una participa en cinco pares.
    nombres_regiones = sorted(
        {
            fila["region_a"]
            for fila in datos
        }
        |
        {
            fila["region_b"]
            for fila in datos
        }
    )

    for region in nombres_regiones:

        pares_region = [
            fila for fila in datos
            if (
                fila["region_a"] == region
                or fila["region_b"] == region
            )
        ]

        cambios_region = np.array(
            [
                fila["cambio"]
                for fila in pares_region
            ],
            dtype=np.float64
        )

        impacto_regiones.append({
            "tipo": tipo,
            "matriz": matriz,
            "metodo": metodo,
            "region": region,
            "pares": len(pares_region),
            "cambio_promedio": redondear(
                np.mean(cambios_region)
            ),
            "aumentan": int(
                np.sum(
                    cambios_region > TOLERANCIA
                )
            ),
            "disminuyen": int(
                np.sum(
                    cambios_region < -TOLERANCIA
                )
            ),
            "sin_cambio": int(
                np.sum(
                    np.abs(cambios_region)
                    <= TOLERANCIA
                )
            )
        })

# ==========================================================
# 6. COMPARAR CANDIDATAS
# ==========================================================

comparaciones = []

for tipo, matrices in CANDIDATAS.items():

    for metodo in ["media", "mediana"]:

        matriz_a, matriz_b = matrices

        datos_a = {
            (
                fila["region_a"],
                fila["region_b"]
            ): fila
            for fila in grupos[
                (tipo, matriz_a, metodo)
            ]
        }

        datos_b = {
            (
                fila["region_a"],
                fila["region_b"]
            ): fila
            for fila in grupos[
                (tipo, matriz_b, metodo)
            ]
        }

        for par in sorted(datos_a):

            cambio_a = datos_a[par]["cambio"]
            cambio_b = datos_b[par]["cambio"]

            diferencia = cambio_a - cambio_b

            if diferencia > TOLERANCIA:
                favorece = matriz_a

            elif diferencia < -TOLERANCIA:
                favorece = matriz_b

            else:
                favorece = "empate"

            comparaciones.append({
                "tipo": tipo,
                "metodo": metodo,
                "region_a": par[0],
                "region_b": par[1],
                "matriz_a": matriz_a,
                "cambio_a": redondear(
                    cambio_a
                ),
                "matriz_b": matriz_b,
                "cambio_b": redondear(
                    cambio_b
                ),
                "diferencia_a_menos_b": redondear(
                    diferencia
                ),
                "favorece": favorece
            })

# ==========================================================
# 7. GUARDAR RESULTADOS
# ==========================================================

CARPETA.mkdir(
    parents=True,
    exist_ok=True
)

guardar_csv(
    ARCHIVO_RESUMEN,
    resumenes,
    [
        "tipo",
        "matriz",
        "metodo",
        "pares",
        "cambio_promedio",
        "cambio_mediano",
        "desviacion_cambios",
        "aumentan",
        "disminuyen",
        "sin_cambio",
        "mejor_cambio",
        "peor_cambio",
        "suma_mejoras",
        "suma_perdidas",
        "concentracion_mejor_par_pct"
    ]
)

guardar_csv(
    ARCHIVO_EXTREMOS,
    extremos,
    [
        "tipo",
        "matriz",
        "metodo",
        "categoria",
        "posicion",
        "region_a",
        "region_b",
        "delta_e_antes",
        "delta_e_despues",
        "cambio",
        "clasificacion"
    ]
)

guardar_csv(
    ARCHIVO_REGIONES,
    impacto_regiones,
    [
        "tipo",
        "matriz",
        "metodo",
        "region",
        "pares",
        "cambio_promedio",
        "aumentan",
        "disminuyen",
        "sin_cambio"
    ]
)

guardar_csv(
    ARCHIVO_COMPARACION,
    comparaciones,
    [
        "tipo",
        "metodo",
        "region_a",
        "region_b",
        "matriz_a",
        "cambio_a",
        "matriz_b",
        "cambio_b",
        "diferencia_a_menos_b",
        "favorece"
    ]
)

# ==========================================================
# 8. MOSTRAR RESUMEN DE CANDIDATAS
# ==========================================================

print("\n" + "=" * 76)
print("RESUMEN DE MATRICES CANDIDATAS")
print("=" * 76)

for fila in resumenes:

    if (
        fila["matriz"]
        not in CANDIDATAS.get(fila["tipo"], [])
    ):
        continue

    print(
        f"{fila['tipo']:13s} | "
        f"{fila['matriz']:23s} | "
        f"{fila['metodo']:7s} | "
        f"Promedio={fila['cambio_promedio']:+8.4f} | "
        f"Mediana={fila['cambio_mediano']:+8.4f} | "
        f"+{fila['aumentan']:2d} "
        f"-{fila['disminuyen']:2d} "
        f"={fila['sin_cambio']:2d} | "
        f"Peor={fila['peor_cambio']:+8.4f}"
    )

print("\n" + "=" * 76)
print("COMPARACION DIRECTA DE CANDIDATAS")
print("=" * 76)

for tipo, matrices in CANDIDATAS.items():

    for metodo in ["media", "mediana"]:

        seleccion = [
            fila for fila in comparaciones
            if (
                fila["tipo"] == tipo
                and fila["metodo"] == metodo
            )
        ]

        a, b = matrices

        victorias_a = sum(
            fila["favorece"] == a
            for fila in seleccion
        )

        victorias_b = sum(
            fila["favorece"] == b
            for fila in seleccion
        )

        empates = sum(
            fila["favorece"] == "empate"
            for fila in seleccion
        )

        print(
            f"{tipo.upper()} | {metodo.upper()}"
        )

        print(
            f"  {a}: {victorias_a} pares"
        )

        print(
            f"  {b}: {victorias_b} pares"
        )

        print(
            f"  Empates: {empates}"
        )

# ==========================================================
# 9. RESULTADO FINAL
# ==========================================================

print("\n" + "=" * 76)
print("ANALISIS FINALIZADO")
print("=" * 76)

print("Filas de consistencia:", len(resumenes))
print("Filas de extremos:", len(extremos))
print("Filas de impacto regional:", len(impacto_regiones))
print("Filas de comparacion:", len(comparaciones))

print("\nArchivos generados:")
print(ARCHIVO_RESUMEN)
print(ARCHIVO_EXTREMOS)
print(ARCHIVO_REGIONES)
print(ARCHIVO_COMPARACION)

print(
    "\nIMPORTANTE: Los resultados describen "
    "diferencias cromaticas computacionales."
)

print(
    "Las regiones y los pares comparten pixeles "
    "de una misma imagen; no representan "
    "observaciones independientes."
)

print(
    "La seleccion definitiva de matrices requiere "
    "evaluacion adicional con otras imagenes."
)
