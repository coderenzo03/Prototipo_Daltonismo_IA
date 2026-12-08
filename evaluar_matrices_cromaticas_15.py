from pathlib import Path
from itertools import combinations
import csv
import numpy as np
from PIL import Image
from daltonlens import simulate
from skimage.color import rgb2lab, deltaE_ciede2000

# ============================================================
# EVALUACION DE SEIS MATRICES EXPERIMENTALES EN 15 IMAGENES
# No altera las imagenes originales ni los CSV de regiones.
# ============================================================
BASE = Path(__file__).resolve().parent
CARPETA_IMAGENES = BASE / 'resultados_ia' / 'evaluacion_15' / 'imagenes_mejoradas'
CARPETA_REGIONES = BASE / 'resultados_cromaticos' / 'regiones_finales_15'
SALIDA = BASE / 'resultados_cromaticos' / 'evaluacion_matrices_15'
ALFA_MAX = 0.8
TAU = 0.25
RADIO_PREDETERMINADO = 3  # Ventana 7 x 7
UMBRAL_CAMBIO = 0.0001  # Tolerancia numerica, no umbral perceptual
IMAGENES = [
    '00768.png', '00780.png', '00769.png', '00740.png', '00708.png',
    '00777.png', '00724.png', '00718.png', '00772.png', '00696.png',
    '00744.png', '00756.png', '00698.png', '00751.png', '00760.png'
]
TIPOS = {
    'protanopia': simulate.Deficiency.PROTAN,
    'deuteranopia': simulate.Deficiency.DEUTAN,
}
# Coeficientes identicos a comparar_matrices_cromaticas.py
MATRICES = {
    'protanopia': {
        'original': [[0.0, 0.0, 0.0], [0.7, 1.0, 0.0], [0.7, 0.0, 1.0]],
        'redistribucion_simple': [[0.0, 0.0, 0.0], [0.7, 0.0, 0.0], [0.7, 0.0, 0.0]],
        'redistribucion_suave': [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.4, 0.0, 0.0]],
    },
    'deuteranopia': {
        'original': [[1.0, 0.7, 0.0], [0.0, 0.0, 0.0], [0.0, 0.7, 1.0]],
        'redistribucion_simple': [[0.0, 0.7, 0.0], [0.0, 0.0, 0.0], [0.0, 0.7, 0.0]],
        'redistribucion_suave': [[0.0, 0.4, 0.0], [0.0, 0.0, 0.0], [0.0, 0.4, 0.0]],
    },
}


def srgb_a_lineal(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lineal_a_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def convertir_uint8(x):
    return np.round(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def localizar_csv_regiones(nombre_imagen):
    stem = Path(nombre_imagen).stem
    ruta = CARPETA_REGIONES / 'regiones_csv' / f'{stem}_regiones_finales.csv'
    if not ruta.is_file():
        raise FileNotFoundError(f'No existe el CSV final de {nombre_imagen}: {ruta}')
    return ruta


def leer_csv(ruta):
    with ruta.open('r', newline='', encoding='utf-8-sig') as archivo:
        muestra = archivo.read(4096)
        archivo.seek(0)
        try:
            dialecto = csv.Sniffer().sniff(muestra, delimiters=',;\t')
            delimitador = dialecto.delimiter
        except csv.Error:
            delimitador = ','
        lector = csv.DictReader(archivo, delimiter=delimitador)
        if not lector.fieldnames:
            raise ValueError(f'CSV sin encabezados: {ruta}')
        filas = list(lector)
    # Normalizar encabezados y valores sin cambiar el archivo original
    normalizadas = []
    for fila in filas:
        normalizadas.append({
            str(k).strip().lower().replace(' ', '_'): (v.strip() if isinstance(v, str) else v)
            for k, v in fila.items() if k is not None
        })
    return normalizadas


def elegir_columna(fila, opciones, descripcion, ruta):
    for columna in opciones:
        if columna in fila and fila[columna] not in (None, ''):
            return fila[columna]
    raise ValueError(
        f'No se encontro {descripcion} en {ruta.name}. '
        f'Columnas disponibles: {list(fila.keys())}'
    )


def cargar_regiones(nombre_imagen):
    ruta = localizar_csv_regiones(nombre_imagen)
    filas = leer_csv(ruta)
    if len(filas) != 6:
        raise ValueError(f'{ruta.name}: se esperaban 6 filas, hay {len(filas)}')
    regiones = []
    for fila in filas:
        nombre = elegir_columna(
            fila, ('region', 'nombre', 'id_region'), 'nombre de region', ruta
        )
        # Priorizar las coordenadas finales, nunca las originales.
        x = elegir_columna(
            fila, ('x_final', 'x_definitivo', 'x_optimizado', 'x_propuesto', 'x'),
            'coordenada X final', ruta
        )
        y = elegir_columna(
            fila, ('y_final', 'y_definitivo', 'y_optimizado', 'y_propuesto', 'y'),
            'coordenada Y final', ruta
        )
        radio_txt = fila.get('radio') or fila.get('radio_parche') or str(RADIO_PREDETERMINADO)
        regiones.append({
            'nombre': str(nombre),
            'x': int(float(x)),
            'y': int(float(y)),
            'radio': int(float(radio_txt)),
        })
    nombres = [r['nombre'] for r in regiones]
    if len(set(nombres)) != 6:
        raise ValueError(f'{ruta.name}: nombres de region duplicados')
    if any(r['radio'] < 0 for r in regiones):
        raise ValueError(f'{ruta.name}: radio negativo')
    return regiones


def validar_entradas():
    if not CARPETA_IMAGENES.is_dir():
        raise FileNotFoundError(f'Falta la carpeta de imagenes: {CARPETA_IMAGENES}')
    if not CARPETA_REGIONES.is_dir():
        raise FileNotFoundError(f'Falta la carpeta de regiones: {CARPETA_REGIONES}')
    datos = []
    for nombre in IMAGENES:
        ruta = CARPETA_IMAGENES / nombre
        if not ruta.is_file():
            raise FileNotFoundError(f'Falta la imagen mejorada: {ruta}')
        regiones = cargar_regiones(nombre)
        with Image.open(ruta) as im:
            ancho, alto = im.size
        for r in regiones:
            x, y, radio = r['x'], r['y'], r['radio']
            if not (radio <= x < ancho - radio and radio <= y < alto - radio):
                raise ValueError(f'{nombre} {r["nombre"]}: region fuera de imagen')
        datos.append((nombre, ruta, regiones))
    return datos


def obtener_colores(imagen, regiones):
    colores = {}
    for region in regiones:
        x, y, radio = region['x'], region['y'], region['radio']
        parche = imagen[y - radio:y + radio + 1, x - radio:x + radio + 1]
        colores[region['nombre']] = parche.astype(np.float64).mean(axis=(0, 1))
    return colores


def calcular_pares(imagen, regiones):
    colores = obtener_colores(imagen, regiones)
    nombres = list(colores)
    rgb = np.array([colores[n] for n in nombres], dtype=np.float64) / 255.0
    lab = rgb2lab(rgb.reshape(1, -1, 3)).reshape(-1, 3)
    pares = {}
    for i, j in combinations(range(len(nombres)), 2):
        de = deltaE_ciede2000(lab[i].reshape(1, 1, 3), lab[j].reshape(1, 1, 3))
        pares[(nombres[i], nombres[j])] = float(de[0, 0])
    if len(pares) != 15:
        raise ValueError('Se esperaban exactamente 15 pares por imagen')
    return pares


def guardar_csv(ruta, filas, columnas):
    with ruta.open('w', newline='', encoding='utf-8-sig') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def main():
    # Validar todas las entradas ANTES de crear salidas.
    datos = validar_entradas()
    carpeta_corregidas = SALIDA / 'imagenes_corregidas'
    carpeta_simuladas = SALIDA / 'imagenes_simuladas'
    carpeta_corregidas.mkdir(parents=True, exist_ok=True)
    carpeta_simuladas.mkdir(parents=True, exist_ok=True)

    simulador = simulate.Simulator_Machado2009()
    filas_pares, filas_imagenes, filas_resumen = [], [], []
    print('=' * 76)
    print('EVALUACION DE MATRICES CROMATICAS - 15 IMAGENES')
    print('=' * 76)
    print(f'Imagenes: {len(datos)} | Regiones: {len(datos)*6} | Pares por imagen: 15')
    print(f'ALFA_MAX={ALFA_MAX} | TAU={TAU} | Simulador: Machado2009')

    for indice, (nombre, ruta, regiones) in enumerate(datos, 1):
        with Image.open(ruta) as im:
            imagen = np.asarray(im.convert('RGB'), dtype=np.uint8)
        x = srgb_a_lineal(imagen.astype(np.float32) / 255.0)

        for tipo, deficiencia in TIPOS.items():
            simulada_original = np.asarray(
                simulador.simulate_cvd(imagen, deficiencia, severity=1.0),
                dtype=np.uint8
            )
            xv = srgb_a_lineal(simulada_original.astype(np.float32) / 255.0)
            error = x - xv
            magnitud = np.linalg.norm(error, axis=2, keepdims=True)
            alfa = ALFA_MAX * np.minimum(1.0, magnitud / TAU)
            pares_referencia = calcular_pares(simulada_original, regiones)

            for nombre_matriz, valores in MATRICES[tipo].items():
                matriz = np.asarray(valores, dtype=np.float32)
                propuesta = x + alfa * (error @ matriz.T)
                porcentaje_recorte = 100.0 * float(np.mean(
                    np.any((propuesta < 0.0) | (propuesta > 1.0), axis=2)
                ))
                corregida = convertir_uint8(lineal_a_srgb(propuesta))
                simulada_corregida = np.asarray(
                    simulador.simulate_cvd(corregida, deficiencia, severity=1.0),
                    dtype=np.uint8
                )
                pares_corregidos = calcular_pares(simulada_corregida, regiones)
                aumentan = disminuyen = sin_cambio = 0

                for (a, b), delta_referencia in pares_referencia.items():
                    delta_corregida = pares_corregidos[(a, b)]
                    cambio = delta_corregida - delta_referencia
                    if cambio > UMBRAL_CAMBIO:
                        estado = 'AUMENTA'
                        aumentan += 1
                    elif cambio < -UMBRAL_CAMBIO:
                        estado = 'DISMINUYE'
                        disminuyen += 1
                    else:
                        estado = 'SIN_CAMBIO'
                        sin_cambio += 1
                    filas_pares.append({
                        'imagen': nombre, 'tipo': tipo, 'matriz': nombre_matriz,
                        'region_a': a, 'region_b': b,
                        'delta_e_referencia': round(delta_referencia, 6),
                        'delta_e_corregida': round(delta_corregida, 6),
                        'cambio_delta_e': round(cambio, 6), 'estado': estado
                    })

                promedio_referencia = float(np.mean(list(pares_referencia.values())))
                promedio_corregida = float(np.mean(list(pares_corregidos.values())))
                filas_imagenes.append({
                    'imagen': nombre, 'tipo': tipo, 'matriz': nombre_matriz,
                    'delta_e_referencia': round(promedio_referencia, 6),
                    'delta_e_corregida': round(promedio_corregida, 6),
                    'cambio_delta_e': round(promedio_corregida - promedio_referencia, 6),
                    'pares_aumentan': aumentan,
                    'pares_disminuyen': disminuyen,
                    'pares_sin_cambio': sin_cambio,
                    'porcentaje_recorte': round(porcentaje_recorte, 6),
                })
                nombre_base = f'{Path(nombre).stem}_{tipo}_{nombre_matriz}'
                Image.fromarray(corregida).save(carpeta_corregidas / f'{nombre_base}.png')
                Image.fromarray(simulada_corregida).save(
                    carpeta_simuladas / f'{nombre_base}_simulada.png'
                )
        print(f'{indice:02d}/15 | {nombre} | 6 configuraciones completadas', flush=True)

    for tipo in TIPOS:
        for nombre_matriz in MATRICES[tipo]:
            grupo = [f for f in filas_imagenes if f['tipo'] == tipo and f['matriz'] == nombre_matriz]
            grupo_pares = [f for f in filas_pares if f['tipo'] == tipo and f['matriz'] == nombre_matriz]
            filas_resumen.append({
                'tipo': tipo, 'matriz': nombre_matriz,
                'imagenes': len(grupo), 'pares_evaluados': len(grupo_pares),
                'delta_e_referencia_promedio': round(float(np.mean([
                    f['delta_e_referencia'] for f in grupo
                ])), 6),
                'delta_e_corregida_promedio': round(float(np.mean([
                    f['delta_e_corregida'] for f in grupo
                ])), 6),
                'cambio_delta_e_promedio': round(float(np.mean([
                    f['cambio_delta_e'] for f in grupo_pares
                ])), 6),
                'pares_aumentan': sum(f['pares_aumentan'] for f in grupo),
                'pares_disminuyen': sum(f['pares_disminuyen'] for f in grupo),
                'pares_sin_cambio': sum(f['pares_sin_cambio'] for f in grupo),
                'recorte_promedio': round(float(np.mean([
                    f['porcentaje_recorte'] for f in grupo
                ])), 6),
            })

    if len(filas_pares) != 1350 or len(filas_imagenes) != 90 or len(filas_resumen) != 6:
        raise RuntimeError('Conteos inesperados: verificar evaluacion antes de exportar')

    guardar_csv(SALIDA / 'evaluacion_1350_pares.csv', filas_pares, [
        'imagen', 'tipo', 'matriz', 'region_a', 'region_b',
        'delta_e_referencia', 'delta_e_corregida', 'cambio_delta_e', 'estado'
    ])
    guardar_csv(SALIDA / 'evaluacion_90_configuraciones.csv', filas_imagenes, [
        'imagen', 'tipo', 'matriz', 'delta_e_referencia', 'delta_e_corregida',
        'cambio_delta_e', 'pares_aumentan', 'pares_disminuyen',
        'pares_sin_cambio', 'porcentaje_recorte'
    ])
    guardar_csv(SALIDA / 'resumen_6_matrices.csv', filas_resumen, [
        'tipo', 'matriz', 'imagenes', 'pares_evaluados',
        'delta_e_referencia_promedio', 'delta_e_corregida_promedio',
        'cambio_delta_e_promedio', 'pares_aumentan', 'pares_disminuyen',
        'pares_sin_cambio', 'recorte_promedio'
    ])

    print('\n' + '=' * 76)
    print('RESUMEN DE LAS SEIS ALTERNATIVAS')
    print('=' * 76)
    for fila in filas_resumen:
        print(
            f"{fila['tipo']:12s} | {fila['matriz']:24s} | "
            f"Cambio DeltaE={fila['cambio_delta_e_promedio']:+.4f} | "
            f"Aumentan={fila['pares_aumentan']:3d} | "
            f"Disminuyen={fila['pares_disminuyen']:3d} | "
            f"Recorte={fila['recorte_promedio']:.2f}%"
        )
    print(f'\nImagenes: {len(datos)} | Configuraciones: {len(filas_imagenes)} | Comparaciones: {len(filas_pares)}')
    print(f'Resultados guardados en: {SALIDA}')
    print('NOTA: ΔE00 mide diferencias cromaticas calculadas bajo simulacion;')
    print('no valida mejoras perceptuales en personas con daltonismo.')


if __name__ == '__main__':
    main()
