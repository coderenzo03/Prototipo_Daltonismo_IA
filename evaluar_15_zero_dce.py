from pathlib import Path
import csv
import sys
import time

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

BASE = Path(__file__).resolve().parent
CARPETA_IA = BASE / 'Zero-DCE_extension' / 'Zero-DCE++'
PESOS = CARPETA_IA / 'snapshots_Zero_DCE++' / 'Epoch99.pth'
INPUT = BASE / 'dataset_lol_v2' / 'Test' / 'Input'
GT = BASE / 'dataset_lol_v2' / 'Test' / 'GT'
SELECCION = BASE / 'seleccion_dataset' / 'seleccion_15_definitiva.csv'
SALIDA = BASE / 'resultados_ia' / 'evaluacion_15'
IMAGENES = SALIDA / 'imagenes_mejoradas'
FACTOR_ESCALA = 12


def verificar_archivos():
    for ruta in (CARPETA_IA / 'model.py', PESOS, SELECCION):
        if not ruta.is_file():
            raise FileNotFoundError(f'No se encontro: {ruta}')
    if not INPUT.is_dir() or not GT.is_dir():
        raise FileNotFoundError('No se encontraron las carpetas Input y GT.')


def cargar_rgb(ruta):
    if not ruta.is_file():
        raise FileNotFoundError(f'No se encontro la imagen: {ruta}')
    with Image.open(ruta) as imagen:
        return np.asarray(imagen.convert('RGB'), dtype=np.uint8)


def evaluar(imagen, referencia):
    psnr = peak_signal_noise_ratio(referencia, imagen, data_range=255)
    ssim = structural_similarity(
        referencia, imagen, data_range=255, channel_axis=2
    )
    return float(psnr), float(ssim)


def main():
    print('=' * 60, flush=True)
    print('EVALUACION DE 15 IMAGENES CON ZERO-DCE++', flush=True)
    print('=' * 60, flush=True)
    verificar_archivos()

    with SELECCION.open('r', encoding='utf-8-sig', newline='') as archivo:
        filas = list(csv.DictReader(archivo))
    if len(filas) != 15:
        raise ValueError(f'Se esperaban 15 imagenes; hay {len(filas)}.')
    nombres = [fila['archivo'].strip() for fila in filas]
    if len(set(nombres)) != 15:
        raise ValueError('Hay nombres de imagen repetidos en el CSV.')

    sys.path.insert(0, str(CARPETA_IA))
    import model

    dispositivo = torch.device('cpu')
    print(f'Dispositivo: {dispositivo}', flush=True)
    red = model.enhance_net_nopool(FACTOR_ESCALA).to(dispositivo)
    estado = torch.load(PESOS, map_location=dispositivo, weights_only=True)
    red.load_state_dict(estado)
    red.eval()
    print('Modelo preentrenado cargado correctamente.', flush=True)

    IMAGENES.mkdir(parents=True, exist_ok=True)
    resultados = []

    for numero, nombre in enumerate(nombres, start=1):
        print(f'\n[{numero:02d}/15] Procesando {nombre}...', flush=True)
        original = cargar_rgb(INPUT / nombre)
        referencia = cargar_rgb(GT / nombre)
        if original.shape != referencia.shape:
            raise ValueError(f'Input y GT tienen dimensiones distintas: {nombre}')

        alto_original, ancho_original = original.shape[:2]
        alto = (alto_original // FACTOR_ESCALA) * FACTOR_ESCALA
        ancho = (ancho_original // FACTOR_ESCALA) * FACTOR_ESCALA
        if alto < 12 or ancho < 12:
            raise ValueError(f'Imagen demasiado pequena: {nombre}')

        original = original[:alto, :ancho]
        referencia = referencia[:alto, :ancho]
        tensor = torch.from_numpy(
            original.astype(np.float32) / 255.0
        ).permute(2, 0, 1).unsqueeze(0).to(dispositivo)

        inicio = time.perf_counter()
        with torch.inference_mode():
            mejorada, _ = red(tensor)
        tiempo = time.perf_counter() - inicio

        resultado = (
            mejorada.clamp(0, 1).squeeze(0).permute(1, 2, 0)
            .cpu().numpy()
        )
        resultado = np.rint(resultado * 255).astype(np.uint8)
        Image.fromarray(resultado).save(IMAGENES / nombre)

        psnr_input, ssim_input = evaluar(original, referencia)
        psnr_ia, ssim_ia = evaluar(resultado, referencia)
        fila = {
            'archivo': nombre,
            'ancho': ancho,
            'alto': alto,
            'psnr_input': round(psnr_input, 4),
            'psnr_ia': round(psnr_ia, 4),
            'diferencia_psnr': round(psnr_ia - psnr_input, 4),
            'ssim_input': round(ssim_input, 4),
            'ssim_ia': round(ssim_ia, 4),
            'diferencia_ssim': round(ssim_ia - ssim_input, 4),
            'tiempo_segundos': round(tiempo, 4),
        }
        resultados.append(fila)
        print(f"PSNR: {psnr_input:.4f} -> {psnr_ia:.4f} dB")
        print(f"SSIM: {ssim_input:.4f} -> {ssim_ia:.4f}")
        print(f'Tiempo: {tiempo:.4f} s')

    ruta_csv = SALIDA / 'resultados_15_zero_dce.csv'
    with ruta_csv.open('w', encoding='utf-8-sig', newline='') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(resultados[0]))
        escritor.writeheader()
        escritor.writerows(resultados)

    print('\n' + '=' * 60)
    print('RESUMEN FINAL DE LAS 15 IMAGENES')
    print('=' * 60)
    print(f'Imagenes procesadas: {len(resultados)}')
    print(f"Mejoras en PSNR: {sum(r['diferencia_psnr'] > 0 for r in resultados)}/15")
    print(f"Mejoras en SSIM: {sum(r['diferencia_ssim'] > 0 for r in resultados)}/15")
    print(f"Variacion media PSNR: {np.mean([r['diferencia_psnr'] for r in resultados]):+.4f} dB")
    print(f"Variacion media SSIM: {np.mean([r['diferencia_ssim'] for r in resultados]):+.4f}")
    print(f"Tiempo medio de inferencia: {np.mean([r['tiempo_segundos'] for r in resultados]):.4f} s")
    print(f'CSV guardado en: {ruta_csv}')
    print(f'Imagenes mejoradas guardadas en: {IMAGENES}')


if __name__ == '__main__':
    main()