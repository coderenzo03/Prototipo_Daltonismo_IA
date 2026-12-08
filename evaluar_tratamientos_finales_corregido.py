"""Evaluacion final R/A/B/C, 15 escenas, dos tipos de daltonismo.

R: GT + daltonizacion convencional.
A: poca luz + daltonizacion convencional.
B: CLAHE + daltonizacion convencional.
C: Zero-DCE++ + correccion adaptativa.

"""
from pathlib import Path
from itertools import combinations
import csv
import numpy as np
from PIL import Image
from daltonlens import simulate
from skimage.color import rgb2lab, deltaE_ciede2000
from scipy.stats import wilcoxon

BASE = Path(__file__).resolve().parent
ENTRADAS = {
    'R': BASE / 'dataset_lol_v2' / 'Test' / 'GT',
    'A': BASE / 'dataset_lol_v2' / 'Test' / 'Input',
    'B': BASE / 'resultados_clahe' / 'evaluacion_15' / 'imagenes_mejoradas',
    'C': BASE / 'resultados_ia' / 'evaluacion_15' / 'imagenes_mejoradas',
}
REGIONES = BASE / 'resultados_cromaticos' / 'regiones_finales_15' / 'regiones_csv'
SALIDA = BASE / 'resultados_cromaticos' / 'tratamientos_finales_RABC'
IMAGENES = [
    '00768.png', '00780.png', '00769.png', '00740.png', '00708.png',
    '00777.png', '00724.png', '00718.png', '00772.png', '00696.png',
    '00744.png', '00756.png', '00698.png', '00751.png', '00760.png',
]
TIPOS = {
    'protanopia': simulate.Deficiency.PROTAN,
    'deuteranopia': simulate.Deficiency.DEUTAN,
}
MATRICES_CONV = {
    'protanopia': np.array([[0., 0., 0.], [0.7, 1., 0.], [0.7, 0., 1.]], dtype=np.float32),
    'deuteranopia': np.array([[1., 0.7, 0.], [0., 0., 0.], [0., 0.7, 1.]], dtype=np.float32),
}
MATRICES_ADAPT = {
    'protanopia': np.array([[0., 0., 0.], [0.4, 0., 0.], [0.4, 0., 0.]], dtype=np.float32),
    'deuteranopia': np.array([[0., 0.7, 0.], [0., 0., 0.], [0., 0.7, 0.]], dtype=np.float32),
}
ALFA_MAX = 0.8
TAU = 0.25


def leer_csv(ruta):
    with ruta.open('r', encoding='utf-8-sig', newline='') as f:
        muestra = f.read(4096)
        f.seek(0)
        try:
            delim = csv.Sniffer().sniff(muestra, delimiters=',;\t').delimiter
        except csv.Error:
            delim = ','
        return [{str(k).strip().lower().replace(' ', '_'): v.strip() if isinstance(v, str) else v
                 for k, v in fila.items() if k is not None}
                for fila in csv.DictReader(f, delimiter=delim)]


def columna(fila, nombres, ruta):
    for n in nombres:
        if fila.get(n) not in (None, ''):
            return fila[n]
    raise ValueError(f'Falta columna {nombres} en {ruta}')


def cargar_regiones(nombre):
    ruta = REGIONES / f'{Path(nombre).stem}_regiones_finales.csv'
    filas = leer_csv(ruta)
    if len(filas) != 6:
        raise ValueError(f'{ruta}: deben existir 6 regiones')
    resultado = []
    for fila in filas:
        resultado.append((
            columna(fila, ('region', 'nombre', 'id_region'), ruta),
            int(float(columna(fila, ('x_final', 'x_definitivo', 'x_optimizado', 'x_propuesto', 'x'), ruta))),
            int(float(columna(fila, ('y_final', 'y_definitivo', 'y_optimizado', 'y_propuesto', 'y'), ruta))),
            int(float(fila.get('radio') or fila.get('radio_parche') or 3)),
        ))
    if len(set(r[0] for r in resultado)) != 6:
        raise ValueError(f'{ruta}: nombres de regiones repetidos')
    return resultado


def cargar_imagen(ruta):
    with Image.open(ruta) as im:
        return np.asarray(im.convert('RGB'), dtype=np.uint8)


def lineal(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92*x, 1.055*np.power(x, 1/2.4)-0.055)


def corregir(imagen, tipo, deficiencia, simulador, adaptativa):
    cvd = np.asarray(simulador.simulate_cvd(imagen, deficiencia, severity=1.0), dtype=np.uint8)
    x = lineal(imagen.astype(np.float32) / 255)
    e = x - lineal(cvd.astype(np.float32) / 255)
    if adaptativa:
        magnitud = np.linalg.norm(e, axis=2, keepdims=True)
        alfa = ALFA_MAX * np.minimum(1., magnitud / TAU)
        matriz = MATRICES_ADAPT[tipo]
    else:
        alfa = ALFA_MAX
        matriz = MATRICES_CONV[tipo]
    corregida = np.rint(srgb(x + alfa*(e @ matriz.T))*255).astype(np.uint8)
    return np.asarray(simulador.simulate_cvd(corregida, deficiencia, severity=1.0), dtype=np.uint8)


def pares_delta_e(imagen, regiones):
    h, w = imagen.shape[:2]
    colores = []
    for nombre, x, y, radio in regiones:
        if not (radio <= x < w-radio and radio <= y < h-radio):
            raise ValueError(f'Region {nombre} fuera de imagen de {w}x{h}')
        colores.append(imagen[y-radio:y+radio+1, x-radio:x+radio+1].astype(np.float64).mean(axis=(0,1)))
    lab = rgb2lab((np.array(colores) / 255).reshape(1, 6, 3)).reshape(6, 3)
    return {(regiones[i][0], regiones[j][0]): float(deltaE_ciede2000(lab[i], lab[j]))
            for i, j in combinations(range(6), 2)}


def guardar(ruta, filas, campos):
    with ruta.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(filas)


def holm(pvalores):
    n = len(pvalores)
    orden = sorted(range(n), key=lambda i: pvalores[i])
    salida = [1.0]*n
    maximo = 0.
    for rango, indice in enumerate(orden):
        maximo = max(maximo, min(1., (n-rango)*pvalores[indice]))
        salida[indice] = maximo
    return salida


def main():
    # Validacion antes de escribir: evita producir resultados parciales.
    for t, carpeta in ENTRADAS.items():
        for nombre in IMAGENES:
            if not (carpeta / nombre).is_file():
                raise FileNotFoundError(f'Falta imagen del tratamiento {t}: {carpeta / nombre}')
    regiones_por_imagen = {n: cargar_regiones(n) for n in IMAGENES}
    # CLAHE y Zero-DCE++ fueron guardadas con recorte desde la esquina
    # superior izquierda. Se compara solamente el area comun, sin interpolar.
    dimensiones_comunes = {}
    for n in IMAGENES:
        tamanos = {t: cargar_imagen(c / n).shape for t, c in ENTRADAS.items()}
        anchos = {t: forma[1] for t, forma in tamanos.items()}
        if len(set(anchos.values())) != 1:
            raise ValueError(f'Anchos diferentes para {n}: {tamanos}; revisar alineacion antes de evaluar.')
        alto_comun = min(forma[0] for forma in tamanos.values())
        ancho_comun = min(forma[1] for forma in tamanos.values())
        # Confirmar el patron de recorte observado; no aceptar diferencias nuevas.
        if not (tamanos['R'] == tamanos['A'] and tamanos['B'] == tamanos['C']
                and tamanos['R'][0] - tamanos['B'][0] == 4):
            raise ValueError(f'Patron de recorte inesperado para {n}: {tamanos}')
        for nombre_region, x, y, radio in regiones_por_imagen[n]:
            if not (radio <= x < ancho_comun - radio and radio <= y < alto_comun - radio):
                raise ValueError(f'{n}: region {nombre_region} fuera del area comun {ancho_comun}x{alto_comun}')
        dimensiones_comunes[n] = (alto_comun, ancho_comun)
    print('Validacion completada: recorte superior-izquierdo a 600x396, sin redimensionar.')
    SALIDA.mkdir(parents=True, exist_ok=True)
    simulador = simulate.Simulator_Machado2009()
    filas_pares, filas_escenas = [], []
    datos = {}
    for indice, nombre in enumerate(IMAGENES, 1):
        regiones = regiones_por_imagen[nombre]
        for tipo, deficiencia in TIPOS.items():
            datos[(nombre, tipo)] = {}
            for t, carpeta in ENTRADAS.items():
                imagen = cargar_imagen(carpeta / nombre)
                alto_comun, ancho_comun = dimensiones_comunes[nombre]
                imagen = imagen[:alto_comun, :ancho_comun]
                simulada = corregir(imagen, tipo, deficiencia, simulador, adaptativa=(t == 'C'))
                pares = pares_delta_e(simulada, regiones)
                promedio = float(np.mean(list(pares.values())))
                datos[(nombre, tipo)][t] = promedio
                filas_escenas.append({'imagen': nombre, 'tipo': tipo, 'tratamiento': t,
                                      'delta_e00_promedio': round(promedio, 6)})
                for (ra, rb), valor in pares.items():
                    filas_pares.append({'imagen': nombre, 'tipo': tipo, 'tratamiento': t,
                                        'region_a': ra, 'region_b': rb, 'delta_e00': round(valor, 6)})
        print(f'{indice:02d}/15 | {nombre} completada', flush=True)

    # Cada escena es UNA observacion; los 15 pares de regiones no son replicas independientes.
    pruebas = []
    for tipo in TIPOS:
        for superior, inferior in [('R','A'), ('C','A'), ('C','B')]:
            dif = np.array([datos[(n,tipo)][superior] - datos[(n,tipo)][inferior] for n in IMAGENES])
            if np.allclose(dif, 0, atol=1e-12):
                p = 1.0
                estadistico = 0.0
            else:
                res = wilcoxon(dif, alternative='greater', zero_method='wilcox', method='auto')
                p = float(res.pvalue)
                estadistico = float(res.statistic)
            pruebas.append({'tipo': tipo, 'contraste': f'{superior}>{inferior}',
                            'n_escenas': len(IMAGENES), 'diferencia_media': round(float(np.mean(dif)), 6),
                            'diferencia_mediana': round(float(np.median(dif)), 6),
                            'escenas_positivas': int(np.sum(dif > 0)),
                            'escenas_negativas': int(np.sum(dif < 0)),
                            'estadistico_wilcoxon': round(estadistico, 6), 'p_unilateral': p})
    ajustados = holm([r['p_unilateral'] for r in pruebas])
    for fila, p in zip(pruebas, ajustados):
        fila['p_holm'] = round(p, 8)
        fila['significativo_0_05'] = 'SI' if p < 0.05 else 'NO'
        fila['p_unilateral'] = round(fila['p_unilateral'], 8)

    guardar(SALIDA/'resultados_1800_pares.csv', filas_pares,
            ['imagen','tipo','tratamiento','region_a','region_b','delta_e00'])
    guardar(SALIDA/'resultados_120_escenas.csv', filas_escenas,
            ['imagen','tipo','tratamiento','delta_e00_promedio'])
    guardar(SALIDA/'pruebas_wilcoxon_holm.csv', pruebas,
            ['tipo','contraste','n_escenas','diferencia_media','diferencia_mediana',
             'escenas_positivas','escenas_negativas','estadistico_wilcoxon','p_unilateral',
             'p_holm','significativo_0_05'])
    with (SALIDA/'resumen_para_informe.txt').open('w', encoding='utf-8') as f:
        f.write('EVALUACION FINAL R/A/B/C - 15 ESCENAS\n')
        f.write('Delta E00 es una medida computacional bajo simulacion; no prueba percepcion humana.\n')
        f.write('Convencional: matriz original y alfa fijo 0.8. Adaptativa: alfa variable y matrices seleccionadas.\n\n')
        for tipo in TIPOS:
            f.write(f'{tipo.upper()}\n')
            for t in ENTRADAS:
                valores = [datos[(n,tipo)][t] for n in IMAGENES]
                f.write(f'  {t}: media Delta E00 = {np.mean(valores):.6f}; mediana = {np.median(valores):.6f}\n')
            for r in pruebas:
                if r['tipo'] == tipo:
                    f.write(f"  {r['contraste']}: diferencia media={r['diferencia_media']:+.6f}; p={r['p_unilateral']}; p Holm={r['p_holm']}; significativo={r['significativo_0_05']}\n")
            f.write('\n')
        f.write('IMPORTANTE: no interpretar una separacion cromatica mayor como prueba directa de mejor vision.\n')
    print('\nEvaluacion terminada. Salida:', SALIDA)
    print('1800 pares; 120 promedios por escena; 6 contrastes con ajuste Holm.')
    for r in pruebas:
        print(r['tipo'], r['contraste'], 'p Holm:', r['p_holm'], 'significativo:', r['significativo_0_05'])


if __name__ == '__main__':
    main()
