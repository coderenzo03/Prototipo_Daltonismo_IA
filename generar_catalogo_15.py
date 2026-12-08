from pathlib import Path
import csv
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path(__file__).resolve().parent
INPUT = BASE / 'dataset_lol_v2' / 'Test' / 'Input'
GT = BASE / 'dataset_lol_v2' / 'Test' / 'GT'
IA = BASE / 'resultados_ia' / 'evaluacion_15' / 'imagenes_mejoradas'
CSV = BASE / 'resultados_ia' / 'evaluacion_15' / 'resultados_15_zero_dce.csv'
SALIDA = BASE / 'resultados_ia' / 'evaluacion_15' / 'catalogo_visual'

ANCHO_IMAGEN = 420
ALTO_IMAGEN = 270
MARGEN = 28
ESPACIO = 16
ALTO_FILA = 345
POR_PAGINA = 5


def fuente(tamano, negrita=False):
    rutas = [
        'C:/Windows/Fonts/arialbd.ttf' if negrita else 'C:/Windows/Fonts/arial.ttf',
        'C:/Windows/Fonts/segoeuib.ttf' if negrita else 'C:/Windows/Fonts/segoeui.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if negrita else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    ]
    for ruta in rutas:
        if Path(ruta).is_file():
            return ImageFont.truetype(ruta, tamano)
    return ImageFont.load_default()


def abrir_imagen(ruta):
    if not ruta.is_file():
        raise FileNotFoundError(f'Falta la imagen: {ruta}')
    with Image.open(ruta) as img:
        return img.convert('RGB')


def miniatura(ruta):
    imagen = abrir_imagen(ruta)
    return ImageOps.contain(imagen, (ANCHO_IMAGEN, ALTO_IMAGEN), Image.Resampling.LANCZOS)


def main():
    if not CSV.is_file():
        raise FileNotFoundError(f'No se encontro el CSV: {CSV}')
    with CSV.open('r', encoding='utf-8-sig', newline='') as archivo:
        filas = list(csv.DictReader(archivo))
    if len(filas) != 15:
        raise ValueError(f'Se esperaban 15 resultados; hay {len(filas)}')

    SALIDA.mkdir(parents=True, exist_ok=True)
    f_titulo = fuente(29, True)
    f_cabecera = fuente(23, True)
    f_fila = fuente(20, True)
    f_detalle = fuente(18)
    ancho = 2 * MARGEN + 3 * ANCHO_IMAGEN + 2 * ESPACIO
    alto = 115 + POR_PAGINA * ALTO_FILA + MARGEN

    for pagina in range(3):
        lienzo = Image.new('RGB', (ancho, alto), '#ffffff')
        dibujo = ImageDraw.Draw(lienzo)
        dibujo.text((MARGEN, 15), f'ZERO-DCE++ | Catalogo visual | Pagina {pagina + 1}/3', font=f_titulo, fill='#132238')
        dibujo.text((MARGEN, 58), 'Input original', font=f_cabecera, fill='#303030')
        dibujo.text((MARGEN + ANCHO_IMAGEN + ESPACIO, 58), 'Zero-DCE++', font=f_cabecera, fill='#303030')
        dibujo.text((MARGEN + 2 * (ANCHO_IMAGEN + ESPACIO), 58), 'GT (referencia)', font=f_cabecera, fill='#303030')

        for indice, fila in enumerate(filas[pagina * POR_PAGINA:(pagina + 1) * POR_PAGINA]):
            nombre = fila['archivo']
            y = 108 + indice * ALTO_FILA
            for columna, carpeta in enumerate((INPUT, IA, GT)):
                imagen = miniatura(carpeta / nombre)
                x = MARGEN + columna * (ANCHO_IMAGEN + ESPACIO)
                lienzo.paste(imagen, (x + (ANCHO_IMAGEN - imagen.width) // 2, y))
            dibujo.text((MARGEN, y + ALTO_IMAGEN + 8), f'{pagina * POR_PAGINA + indice + 1:02d}. {nombre}', font=f_fila, fill='#152f4f')
            texto = (f"PSNR: {float(fila['psnr_input']):.2f} -> {float(fila['psnr_ia']):.2f} dB   |   "
                     f"SSIM: {float(fila['ssim_input']):.3f} -> {float(fila['ssim_ia']):.3f}")
            dibujo.text((MARGEN, y + ALTO_IMAGEN + 35), texto, font=f_detalle, fill='#454545')
            dibujo.line((MARGEN, y + ALTO_FILA - 8, ancho - MARGEN, y + ALTO_FILA - 8), fill='#dddddd', width=2)

        ruta = SALIDA / f'catalogo_zero_dce_pagina_{pagina + 1}.jpg'
        lienzo.save(ruta, quality=92, subsampling=0)
        print(f'Generado: {ruta}')

    print('\nListo: 3 laminas, 15 comparaciones Input / IA / GT.')
    print('Nota: estas laminas muestran evidencia visual, no una validacion de daltonismo.')


if __name__ == '__main__':
    main()