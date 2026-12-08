
from pathlib import Path
import hashlib
import csv
from collections import defaultdict

BASE = Path(__file__).resolve().parent

CARPETA_GT = BASE / "dataset_lol_v2" / "Test" / "GT"
CARPETA_INPUT = BASE / "dataset_lol_v2" / "Test" / "Input"

SALIDA = BASE / "seleccion_dataset"
SALIDA.mkdir(exist_ok=True)


def calcular_hash(ruta):
    sha = hashlib.sha256()

    with open(ruta, "rb") as archivo:
        for bloque in iter(
            lambda: archivo.read(1024 * 1024),
            b""
        ):
            sha.update(bloque)

    return sha.hexdigest()


def detectar_duplicados(carpeta):
    grupos = defaultdict(list)

    for ruta in sorted(carpeta.glob("*.png")):
        hash_archivo = calcular_hash(ruta)
        grupos[hash_archivo].append(ruta.name)

    return [
        archivos
        for archivos in grupos.values()
        if len(archivos) > 1
    ]


duplicados_gt = detectar_duplicados(CARPETA_GT)
duplicados_input = detectar_duplicados(CARPETA_INPUT)

print("=" * 55)
print("VERIFICACION DE DUPLICADOS EXACTOS")
print("=" * 55)

print("\nDUPLICADOS EN GT:")

for grupo in duplicados_gt:
    print(" | ".join(grupo))

print("\nDUPLICADOS EN INPUT:")

for grupo in duplicados_input:
    print(" | ".join(grupo))


ruta_csv = SALIDA / "duplicados_exactos.csv"

with open(
    ruta_csv,
    "w",
    newline="",
    encoding="utf-8-sig"
) as archivo:

    escritor = csv.writer(archivo)

    escritor.writerow([
        "tipo",
        "grupo",
        "archivos"
    ])

    for tipo, grupos in [
        ("GT", duplicados_gt),
        ("Input", duplicados_input)
    ]:
        for numero, grupo in enumerate(grupos, 1):
            escritor.writerow([
                tipo,
                numero,
                " | ".join(grupo)
            ])


print("\n" + "=" * 55)
print("RESUMEN")
print("=" * 55)

print(
    f"Grupos duplicados GT: {len(duplicados_gt)}"
)

print(
    f"Grupos duplicados Input: {len(duplicados_input)}"
)

print(f"\nArchivo generado: {ruta_csv}")

print("\nVERIFICACION FINALIZADA")
