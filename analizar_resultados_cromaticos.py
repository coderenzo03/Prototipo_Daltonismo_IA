#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analisis reproducible de resultados cromaticos (15 imagenes, 6 matrices).

No modifica las mediciones originales. Solo requiere Python estandar.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import sys

BASE = Path(__file__).resolve().parent
ENTRADA = BASE / 'resultados_cromaticos' / 'evaluacion_matrices_15'
SALIDA = BASE / 'resultados_cromaticos' / 'analisis_final'
MATRICES = ('original', 'redistribucion_simple', 'redistribucion_suave')
TIPOS = ('protanopia', 'deuteranopia')


def leer_csv(ruta, columnas):
    if not ruta.is_file():
        raise FileNotFoundError(f'No existe: {ruta}')
    with ruta.open('r', encoding='utf-8-sig', newline='') as f:
        lector = csv.DictReader(f)
        faltantes = set(columnas) - set(lector.fieldnames or [])
        if faltantes:
            raise ValueError(f'{ruta.name}: faltan columnas: {sorted(faltantes)}')
        return list(lector)


def numero(fila, campo):
    return float(str(fila[campo]).strip().replace(',', '.'))


def escribir_csv(ruta, filas, columnas):
    with ruta.open('w', encoding='utf-8-sig', newline='') as f:
        escritor = csv.DictWriter(f, fieldnames=columnas, extrasaction='ignore')
        escritor.writeheader()
        escritor.writerows(filas)


def fmt(valor, decimales=4):
    return f'{valor:+.{decimales}f}'


def main():
    configuraciones = leer_csv(ENTRADA / 'evaluacion_90_configuraciones.csv',
        ['imagen', 'tipo', 'matriz', 'cambio_delta_e', 'porcentaje_recorte',
         'pares_aumentan', 'pares_disminuyen', 'pares_sin_cambio'])
    pares = leer_csv(ENTRADA / 'evaluacion_1350_pares.csv',
        ['imagen', 'tipo', 'matriz', 'region_a', 'region_b',
         'delta_e_referencia', 'delta_e_corregida', 'cambio_delta_e'])

    if len(configuraciones) != 90 or len(pares) != 1350:
        raise ValueError(f'Se esperaban 90 configuraciones y 1350 pares; '
                         f'se encontraron {len(configuraciones)} y {len(pares)}')
    imagenes = sorted({r['imagen'] for r in configuraciones})
    if len(imagenes) != 15:
        raise ValueError(f'Se esperaban 15 imagenes, hay {len(imagenes)}')
    claves_config = Counter((r['imagen'], r['tipo'], r['matriz']) for r in configuraciones)
    claves_pares = Counter((r['imagen'], r['tipo'], r['matriz']) for r in pares)
    for imagen in imagenes:
        for tipo in TIPOS:
            for matriz in MATRICES:
                clave = (imagen, tipo, matriz)
                if claves_config[clave] != 1 or claves_pares[clave] != 15:
                    raise ValueError(f'Conteos incompletos/duplicados para {clave}: '
                                     f'config={claves_config[clave]}, pares={claves_pares[clave]}')
    if any(r['tipo'] not in TIPOS or r['matriz'] not in MATRICES for r in configuraciones + pares):
        raise ValueError('Se detectaron tipos o matrices desconocidos')

    SALIDA.mkdir(parents=True, exist_ok=True)
    resumen = []
    por_imagen = []
    reporte = [
        'ANALISIS FINAL DE MATRICES CROMATICAS - 15 IMAGENES',
        '=' * 65,
        'Fuente: CSV originales de evaluacion_matrices_15',
        'Unidad: diferencia de color CIEDE2000 (DeltaE00) bajo simulacion.',
        'Cambio = DeltaE corregida - DeltaE de referencia.',
        'Un cambio positivo NO demuestra mejora perceptual humana.',
        'El recorte RGB es porcentaje de pixeles fuera de rango antes de limitar.',
        'Los 15 pares por imagen no son observaciones independientes.',
        '', 'RESUMEN POR TIPO Y MATRIZ', '-' * 65,
    ]
    for tipo in TIPOS:
        for matriz in MATRICES:
            grupo = [r for r in configuraciones if r['tipo'] == tipo and r['matriz'] == matriz]
            gp = [r for r in pares if r['tipo'] == tipo and r['matriz'] == matriz]
            cambios_img = [numero(r, 'cambio_delta_e') for r in grupo]
            recortes = [numero(r, 'porcentaje_recorte') for r in grupo]
            cambios_pares = [numero(r, 'cambio_delta_e') for r in gp]
            positivos = sum(x > 0 for x in cambios_img)
            negativos = sum(x < 0 for x in cambios_img)
            neutros = len(grupo) - positivos - negativos
            fila = {
                'tipo': tipo, 'matriz': matriz, 'imagenes': len(grupo),
                'imagenes_deltae_positivo': positivos, 'imagenes_deltae_negativo': negativos,
                'imagenes_deltae_cero': neutros,
                'cambio_deltae_promedio': round(mean(cambios_img), 6),
                'cambio_deltae_mediana_imagen': round(median(cambios_img), 6),
                'recorte_promedio_pct': round(mean(recortes), 6),
                'recorte_maximo_pct': round(max(recortes), 6),
                'pares_aumentan': sum(int(r['pares_aumentan']) for r in grupo),
                'pares_disminuyen': sum(int(r['pares_disminuyen']) for r in grupo),
                'pares_sin_cambio': sum(int(r['pares_sin_cambio']) for r in grupo),
                'peor_cambio_par': round(min(cambios_pares), 6),
            }
            resumen.append(fila)
            reporte.append(
                f"{tipo:12s} | {matriz:24s} | media={fmt(fila['cambio_deltae_promedio'])} "
                f"| imagenes +/{chr(45)}={positivos}/{negativos} "
                f"| recorte medio={fila['recorte_promedio_pct']:.2f}% "
                f"| peor par={fmt(fila['peor_cambio_par'])}"
            )
            for r in grupo:
                por_imagen.append({
                    'imagen': r['imagen'], 'tipo': tipo, 'matriz': matriz,
                    'cambio_delta_e': r['cambio_delta_e'],
                    'clasificacion': 'AUMENTA' if numero(r, 'cambio_delta_e') > 0 else (
                        'DISMINUYE' if numero(r, 'cambio_delta_e') < 0 else 'IGUAL'),
                    'porcentaje_recorte': r['porcentaje_recorte'],
                    'pares_aumentan': r['pares_aumentan'],
                    'pares_disminuyen': r['pares_disminuyen'],
                    'pares_sin_cambio': r['pares_sin_cambio'],
                })

    peores = sorted(pares, key=lambda r: numero(r, 'cambio_delta_e'))[:30]
    regiones = defaultdict(lambda: {'apariciones': 0, 'perdida_acumulada': 0.0, 'peor_cambio': 0.0})
    # Contamos solo perdidas en pares; cada par aporta a ambas regiones.
    for r in pares:
        cambio = numero(r, 'cambio_delta_e')
        if cambio >= 0:
            continue
        for region in (r['region_a'], r['region_b']):
            clave = (r['imagen'], r['tipo'], r['matriz'], region)
            info = regiones[clave]
            info['apariciones'] += 1
            info['perdida_acumulada'] += -cambio
            info['peor_cambio'] = min(info['peor_cambio'], cambio)
    filas_regiones = [
        {'imagen': k[0], 'tipo': k[1], 'matriz': k[2], 'region': k[3],
         'pares_con_perdida': v['apariciones'],
         'suma_magnitudes_perdida': round(v['perdida_acumulada'], 6),
         'peor_cambio_delta_e': round(v['peor_cambio'], 6)}
        for k, v in regiones.items()
    ]
    filas_regiones.sort(key=lambda r: (-r['suma_magnitudes_perdida'], r['imagen'], r['tipo']))

    escribir_csv(SALIDA / 'resumen_estadistico_6_matrices.csv', resumen, list(resumen[0]))
    escribir_csv(SALIDA / 'resultados_por_imagen_90.csv', por_imagen, list(por_imagen[0]))
    escribir_csv(SALIDA / 'peores_30_pares.csv', peores, list(peores[0]))
    escribir_csv(SALIDA / 'regiones_con_perdidas.csv', filas_regiones,
                 ['imagen', 'tipo', 'matriz', 'region', 'pares_con_perdida',
                  'suma_magnitudes_perdida', 'peor_cambio_delta_e'])

    reporte.extend(['', 'DIEZ PARES CON MAYOR REDUCCION DE DELTAE00', '-' * 65])
    for r in peores[:10]:
        reporte.append(f"{r['imagen']} | {r['tipo']:12s} | {r['matriz']:24s} "
                       f"| {r['region_a']}-{r['region_b']} | "
                       f"{fmt(numero(r, 'cambio_delta_e'))}")
    reporte.extend(['', 'DIEZ REGIONES CON MAYOR SUMA DE PERDIDAS', '-' * 65])
    for r in filas_regiones[:10]:
        reporte.append(f"{r['imagen']} | {r['tipo']:12s} | {r['matriz']:24s} "
                       f"| {r['region']} | suma={r['suma_magnitudes_perdida']:.3f} "
                       f"| pares={r['pares_con_perdida']}")
    reporte.extend([
        '', 'INTERPRETACION Y LIMITACIONES', '-' * 65,
        '1. La mayor separacion promedio no garantiza que todos los pares mejoren.',
        '2. Las regiones con perdidas no son necesariamente regiones mal elegidas.',
        '3. Las regiones no fueron clasificadas aqui como pares de confusion rojo-verde.',
        '4. El porcentaje de recorte no equivale a calidad visual subjetiva.',
        '5. No se aplican pruebas de significancia a pares dependientes.',
        '6. No seleccionar una matriz definitiva solo por el promedio de DeltaE00.',
        '7. Falta inspeccion visual y, para afirmaciones perceptuales, validacion humana.',
    ])
    (SALIDA / 'informe_analisis_final.txt').write_text('\n'.join(reporte) + '\n', encoding='utf-8-sig')

    print('\n'.join(reporte[:12]))
    print('\nARCHIVOS GENERADOS:')
    for ruta in sorted(SALIDA.iterdir()):
        print(' -', ruta.name)
    print('\nNo se modificaron los CSV originales.')
    print('Carpeta:', SALIDA)


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
