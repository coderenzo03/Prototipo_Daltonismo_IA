"""Benchmark del tratamiento C: Zero-DCE++ y correccion adaptativa.

No modifica archivos del proyecto. Los resultados se guardan en
resultados_rendimiento/. Mide CPU local; NO emula hardware de borde.
"""
from pathlib import Path
import csv
import os
import sys
import time
import statistics

import numpy as np
import psutil
import torch
from PIL import Image
from daltonlens import simulate

import evaluar_tratamientos_finales_corregido as final

BASE = Path(__file__).resolve().parent
CARPETA_IA = BASE / 'Zero-DCE_extension' / 'Zero-DCE++'
PESOS = CARPETA_IA / 'snapshots_Zero_DCE++' / 'Epoch99.pth'
INPUT = BASE / 'dataset_lol_v2' / 'Test' / 'Input'
SALIDA = BASE / 'resultados_rendimiento'
FACTOR_ESCALA = 12
REPETICIONES = 3


def cargar_modelo():
    if not (CARPETA_IA / 'model.py').is_file() or not PESOS.is_file():
        raise FileNotFoundError('Falta model.py o Epoch99.pth')
    sys.path.insert(0, str(CARPETA_IA))
    import model
    red = model.enhance_net_nopool(FACTOR_ESCALA).to(torch.device('cpu'))
    estado = torch.load(PESOS, map_location='cpu', weights_only=True)
    red.load_state_dict(estado)
    red.eval()
    return red


def cargar_tensor(nombre):
    with Image.open(INPUT / nombre) as im:
        original = np.asarray(im.convert('RGB'), dtype=np.uint8)
    h, w = original.shape[:2]
    h, w = (h // FACTOR_ESCALA) * FACTOR_ESCALA, (w // FACTOR_ESCALA) * FACTOR_ESCALA
    if h < FACTOR_ESCALA or w < FACTOR_ESCALA:
        raise ValueError(f'Imagen demasiado pequena: {nombre}')
    original = np.ascontiguousarray(original[:h, :w])
    tensor = torch.from_numpy(original.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return tensor, w, h


def inferir(red, tensor):
    with torch.inference_mode():
        mejorada, _ = red(tensor)
    return np.rint(mejorada.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def medir(funcion, proceso):
    # CPU porcentual del proceso: delta de tiempo CPU / delta de reloj.
    # No es CPU global; puede superar 100% con varios nucleos.
    cpu_inicio = proceso.cpu_times()
    rss_inicio = proceso.memory_info().rss
    inicio = time.perf_counter()
    resultado = funcion()
    duracion = time.perf_counter() - inicio
    cpu_fin = proceso.cpu_times()
    rss_fin = proceso.memory_info().rss
    cpu_s = (cpu_fin.user + cpu_fin.system) - (cpu_inicio.user + cpu_inicio.system)
    cpu_pct = 100 * cpu_s / duracion if duracion else 0
    return resultado, duracion * 1000, cpu_pct, rss_inicio / 1048576, rss_fin / 1048576


def main():
    faltantes = [n for n in final.IMAGENES if not (INPUT / n).is_file()]
    if faltantes:
        raise FileNotFoundError(f'Faltan imagenes: {faltantes}')
    if len(final.IMAGENES) != 15:
        raise ValueError('Se esperaban 15 imagenes')

    SALIDA.mkdir(parents=True, exist_ok=True)
    red = cargar_modelo()
    simulador = simulate.Simulator_Machado2009()
    proceso = psutil.Process(os.getpid())
    filas = []
    print('Evaluacion local CPU del tratamiento C; no es emulacion de borde.')
    print('La correccion incluye la simulacion final de daltonismo.')
    print(f'Imagenes: {len(final.IMAGENES)} | Repeticiones: {REPETICIONES}')

    # Calentamiento fuera de las mediciones
    tensor, _, _ = cargar_tensor(final.IMAGENES[0])
    mejorada = inferir(red, tensor)
    for tipo, deficiencia in final.TIPOS.items():
        final.corregir(mejorada, tipo, deficiencia, simulador, adaptativa=True)

    for i, nombre in enumerate(final.IMAGENES, 1):
        tensor, ancho, alto = cargar_tensor(nombre)
        for repeticion in range(1, REPETICIONES + 1):
            mejorada, t_ia, cpu_ia, rss_ia_inicio, rss_ia_fin = medir(lambda: inferir(red, tensor), proceso)
            for tipo, deficiencia in final.TIPOS.items():
                _, t_corr, cpu_corr, rss_corr_inicio, rss_corr_fin = medir(
                    lambda tipo=tipo, deficiencia=deficiencia: final.corregir(
                        mejorada, tipo, deficiencia, simulador, adaptativa=True
                    ), proceso
                )
                total = t_ia + t_corr
                filas.append({
                    'imagen': nombre, 'repeticion': repeticion, 'tipo': tipo,
                    'ancho': ancho, 'alto': alto,
                    'tiempo_zero_dce_ms': round(t_ia, 4),
                    'tiempo_correccion_y_simulacion_ms': round(t_corr, 4),
                    'tiempo_total_ms': round(total, 4),
                    'imagenes_por_segundo_estimadas': round(1000 / total, 4),
                    'cpu_proceso_ia_pct': round(cpu_ia, 2),
                    'cpu_proceso_correccion_pct': round(cpu_corr, 2),
                    'rss_ia_inicio_mb': round(rss_ia_inicio, 2),
                    'rss_ia_fin_mb': round(rss_ia_fin, 2),
                    'rss_correccion_inicio_mb': round(rss_corr_inicio, 2),
                    'rss_correccion_fin_mb': round(rss_corr_fin, 2),
                })
        print(f'[{i:02d}/15] {nombre} | {ancho}x{alto}', flush=True)

    destino = SALIDA / 'rendimiento_15_imagenes.csv'
    with destino.open('w', encoding='utf-8-sig', newline='') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    resumen = []
    for tipo in final.TIPOS:
        grupo = [fila for fila in filas if fila['tipo'] == tipo]
        resumen.append({
            'tipo': tipo,
            'imagenes': len(final.IMAGENES),
            'repeticiones_por_imagen': REPETICIONES,
            'mediciones': len(grupo),
            'promedio_zero_dce_ms': round(statistics.mean(f['tiempo_zero_dce_ms'] for f in grupo), 3),
            'promedio_correccion_y_simulacion_ms': round(statistics.mean(f['tiempo_correccion_y_simulacion_ms'] for f in grupo), 3),
            'promedio_total_ms': round(statistics.mean(f['tiempo_total_ms'] for f in grupo), 3),
            'rendimiento_estimado_imagenes_s': round(1000 / statistics.mean(f['tiempo_total_ms'] for f in grupo), 3),
            'rss_final_promedio_mb': round(statistics.mean(f['rss_correccion_fin_mb'] for f in grupo), 2),
            'cpu_proceso_correccion_promedio_pct': round(statistics.mean(f['cpu_proceso_correccion_pct'] for f in grupo), 2),
        })

    resumen_path = SALIDA / 'resumen_rendimiento.csv'
    with resumen_path.open('w', encoding='utf-8-sig', newline='') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(resumen[0]))
        escritor.writeheader()
        escritor.writerows(resumen)

    print('\nRESUMEN (mediciones locales CPU, sin emulacion de borde)')
    for fila in resumen:
        print(f"{fila['tipo']}: {fila['promedio_total_ms']} ms total; "
              f"{fila['rendimiento_estimado_imagenes_s']} imagenes/s estimadas; "
              f"RSS final promedio {fila['rss_final_promedio_mb']} MB")
    print(f'CSV detallado: {destino}')
    print(f'CSV resumen: {resumen_path}')
    print('Nota: RSS no es memoria pico; CPU porcentual es una estimacion por intervalo del proceso.')


if __name__ == '__main__':
    main()
