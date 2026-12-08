from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
ORIGINALES = BASE / 'dataset_lol_v2' / 'Test' / 'Input'
MEJORADAS = BASE / 'resultados_ia' / 'evaluacion_15' / 'imagenes_mejoradas'
EVALUACION = BASE / 'resultados_cromaticos' / 'evaluacion_matrices_15'
CORREGIDAS = EVALUACION / 'imagenes_corregidas'
SIMULADAS = EVALUACION / 'imagenes_simuladas'
SALIDA = BASE / 'resultados_cromaticos' / 'comparaciones_finales_15'

IMAGENES = ['00768', '00780', '00769', '00740', '00708', '00777', '00724',
            '00718', '00772', '00696', '00744', '00756', '00698', '00751', '00760']
CONFIGURACIONES = {
    'protanopia': 'redistribucion_suave',
    'deuteranopia': 'redistribucion_simple',
}

ANCHO_PANEL, ALTO_PANEL = 390, 300
MARGEN, CABECERA, PIE = 16, 55, 32
TITULOS = ['Original con baja luz', 'Mejorada con IA', 'Correccion cromatica', 'Simulacion del resultado']


def cargar(ruta):
    if not ruta.is_file():
        raise FileNotFoundError(f'No se encontro: {ruta}')
    with Image.open(ruta) as imagen:
        return imagen.convert('RGB').copy()


def fuente(tamano):
    for ruta in ['C:/Windows/Fonts/arial.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(ruta).exists():
            return ImageFont.truetype(ruta, tamano)
    return ImageFont.load_default()


def crear_lamina(imagenes, identificador, tipo, matriz):
    ancho = 4 * ANCHO_PANEL + 5 * MARGEN
    alto = ALTO_PANEL + CABECERA + PIE + 2 * MARGEN
    lienzo = Image.new('RGB', (ancho, alto), '#f6f7f9')
    dib = ImageDraw.Draw(lienzo)
    dib.text((MARGEN, 12), f'Imagen {identificador} | {tipo} | {matriz}',
             fill='#172334', font=fuente(20))
    for i, (imagen, titulo) in enumerate(zip(imagenes, TITULOS)):
        x = MARGEN + i * (ANCHO_PANEL + MARGEN)
        y = CABECERA + MARGEN
        dib.rectangle((x - 1, y - 1, x + ANCHO_PANEL, y + ALTO_PANEL),
                      outline='#c7ced8', width=1)
        panel = ImageOps.contain(imagen, (ANCHO_PANEL, ALTO_PANEL), Image.Resampling.LANCZOS)
        fondo = Image.new('RGB', (ANCHO_PANEL, ALTO_PANEL), '#20252b')
        fondo.paste(panel, ((ANCHO_PANEL - panel.width) // 2, (ALTO_PANEL - panel.height) // 2))
        lienzo.paste(fondo, (x, y))
        dib.text((x, y + ALTO_PANEL + 8), titulo, fill='#172334', font=fuente(16))
    return lienzo


def main():
    # Validar todos los archivos antes de escribir resultados.
    trabajos = []
    for identificador in IMAGENES:
        original = ORIGINALES / f'{identificador}.png'
        mejorada = MEJORADAS / f'{identificador}.png'
        for tipo, matriz in CONFIGURACIONES.items():
            prefijo = f'{identificador}_{tipo}_{matriz}'
            corregida = CORREGIDAS / f'{prefijo}.png'
            simulada = SIMULADAS / f'{prefijo}_simulada.png'
            for ruta in (original, mejorada, corregida, simulada):
                if not ruta.is_file():
                    raise FileNotFoundError(f'Falta archivo requerido: {ruta}')
            trabajos.append((identificador, tipo, matriz, (original, mejorada, corregida, simulada)))

    SALIDA.mkdir(parents=True, exist_ok=True)
    for i, (identificador, tipo, matriz, rutas) in enumerate(trabajos, 1):
        imagenes = [cargar(ruta) for ruta in rutas]
        lamina = crear_lamina(imagenes, identificador, tipo, matriz)
        destino = SALIDA / f'{identificador}_{tipo}_comparacion.png'
        lamina.save(destino)
        print(f'{i:02d}/30 | {destino.name}')

    nota = SALIDA / 'LEEME.txt'
    nota.write_text(
        '30 laminas comparativas: 15 imagenes x 2 tipos de daltonismo.\n'
        'Protanopia: redistribucion_suave. Deuteranopia: redistribucion_simple.\n'
        'Cada lamina presenta original oscuro, imagen mejorada con IA,\n'
        'imagen corregida y simulacion del resultado corregido.\n'
        'Las matrices son candidatas experimentales, no validadas con usuarios.\n'
        'La cuarta columna es una simulacion, no una medicion de vision humana.\n',
        encoding='utf-8'
    )
    print(f'\nLISTO: 30 comparaciones guardadas en {SALIDA}')
    print('No se modificaron las imagenes ni los CSV originales.')


if __name__ == '__main__':
    main()
