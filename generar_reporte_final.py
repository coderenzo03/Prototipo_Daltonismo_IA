"""Genera un informe PDF desde los resultados EXISTENTES del proyecto.
Ejecutar: python generar_reporte_final.py
No reejecuta experimentos ni modifica los archivos de origen.
"""
from pathlib import Path
from collections import Counter
import csv, re, io, math, textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, KeepTogether, LongTable, HRFlowable)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from xml.sax.saxutils import escape

BASE = Path(__file__).resolve().parent
CROM = BASE/'resultados_cromaticos'
FINAL = CROM/'tratamientos_finales_RABC'
SALIDA = BASE/'REPORTE_FINAL_AUTOMATICO'
SALIDA.mkdir(exist_ok=True)
PDF = SALIDA/'Reporte_completo_prototipo_daltonismo_IA.pdf'
FIG = SALIDA/'graficos_generados'
FIG.mkdir(exist_ok=True)
ESCENAS = ['00768','00780','00769','00740','00708','00777','00724','00718','00772','00696','00744','00756','00698','00751','00760']

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='PortadaPropia',parent=styles['Title'],fontSize=23,leading=29,spaceAfter=20,textColor=colors.HexColor('#16324f')))
styles.add(ParagraphStyle(name='H1Propio',parent=styles['Heading1'],fontSize=15,leading=19,spaceBefore=17,spaceAfter=9,textColor=colors.HexColor('#16324f')))
styles.add(ParagraphStyle(name='H2Propio',parent=styles['Heading2'],fontSize=11.5,leading=15,spaceBefore=12,spaceAfter=6,textColor=colors.HexColor('#21618c')))
styles.add(ParagraphStyle(name='CuerpoPropio',parent=styles['BodyText'],fontSize=9,leading=13,spaceAfter=7))
styles.add(ParagraphStyle(name='NotaPropia',parent=styles['BodyText'],fontSize=8,leading=11,textColor=colors.HexColor('#536471'),spaceAfter=6))
styles.add(ParagraphStyle(name='CeldaPropia',parent=styles['BodyText'],fontSize=7.3,leading=9))
styles.add(ParagraphStyle(name='PieFigura',parent=styles['BodyText'],fontSize=8,leading=11,alignment=TA_CENTER,spaceAfter=10))
story=[]
inventario=[]

def P(s, style='CuerpoPropio'):
    story.append(Paragraph(escape(str(s)),styles[style]))
def H(s, nivel=1): P(s,'H1Propio' if nivel==1 else 'H2Propio')
def leer_csv(path):
    if not path.exists(): return []
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        muestra=f.read(4096); f.seek(0)
        try: delim=csv.Sniffer().sniff(muestra,delimiters=',;\t').delimiter
        except csv.Error: delim=','
        return list(csv.DictReader(f,delimiter=delim))
def tabla(filas, columnas=None, max_filas=None):
    if not filas: P('No se encontraron datos para esta tabla.','NotaPropia'); return
    if columnas is None: columnas=list(filas[0].keys())
    datos=[[Paragraph(escape(str(k).replace('_',' ')),styles['CeldaPropia']) for k in columnas]]
    for fila in (filas if max_filas is None else filas[:max_filas]):
        datos.append([Paragraph(escape(str(fila.get(k,''))),styles['CeldaPropia']) for k in columnas])
    ancho=(17.4*cm)/len(columnas)
    t=LongTable(datos,colWidths=[ancho]*len(columnas),repeatRows=1,hAlign='CENTER')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5eef5')),
        ('GRID',(0,0),(-1,-1),0.25,colors.HexColor('#cbd5df')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f7fafc')]),
        ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
    story.append(t);story.append(Spacer(1,9))
def imagen(path, pie=None, ancho=16.8*cm, alto_max=20*cm):
    try:
        with PILImage.open(path) as im: w,h=im.size
        escala=min(ancho/w,alto_max/h)
        story.append(Image(str(path),width=w*escala,height=h*escala))
        story.append(Paragraph(escape(pie or path.name),styles['PieFigura']))
        inventario.append(str(path.relative_to(BASE)) if path.is_relative_to(BASE) else str(path))
    except Exception as exc: P(f'No se pudo incorporar {path.name}: {exc}','NotaPropia')
def numero(v):
    try: return float(v)
    except (ValueError,TypeError): return float('nan')
def promedio(arr):
    vals=[numero(v) for v in arr];vals=[x for x in vals if math.isfinite(x)]
    return float(np.mean(vals)) if vals else float('nan')
def graficar_barras(grupos, ruta, titulo, ylabel='Delta E00'):
    if not grupos:return
    fig,ax=plt.subplots(figsize=(10,5.5))
    claves=list(grupos); xs=np.arange(len(claves)); tipos=list(next(iter(grupos.values())))
    ancho=.72/max(len(tipos),1)
    for i,tipo in enumerate(tipos):
        vals=[grupos[k].get(tipo,float('nan')) for k in claves]
        bars=ax.bar(xs-.36+ancho*(i+.5),vals,ancho,label=tipo)
        for b,v in zip(bars,vals):
            if math.isfinite(v):ax.text(b.get_x()+b.get_width()/2,v,f'{v:.2f}',ha='center',va='bottom',fontsize=8)
    ax.set_xticks(xs,claves);ax.set_title(titulo);ax.set_ylabel(ylabel);ax.legend();ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(ruta,dpi=160);plt.close(fig)

def footer(canvas,doc):
    canvas.saveState();canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#5b6670'))
    canvas.drawString(2*cm,1.25*cm,'Prototipo de mejora de imagenes para deficiencias de vision cromatica')
    canvas.drawRightString(19.2*cm,1.25*cm,f'Pagina {doc.page}')
    canvas.restoreState()

P('REPORTE TECNICO INTEGRAL','PortadaPropia')
P('Prototipo de mejora de imagenes con inteligencia artificial y correccion cromatica adaptativa para condiciones de baja iluminacion', 'H1Propio')
P('Documento generado automaticamente desde los archivos del proyecto. Los resultados reportados provienen de los CSV originales; no se generan ni simulan nuevas mediciones.','NotaPropia')
P(f'Carpeta del proyecto: {BASE}')
P('Alcance: 15 escenas seleccionadas, protanopia y deuteranopia, cuatro tratamientos R/A/B/C, evaluacion de matrices y evidencias visuales disponibles.')
P('Advertencia metodologica: Delta E00 calculado bajo simulacion no equivale a una validacion perceptual con participantes. Una mayor separacion cromatica no garantiza por si sola mayor accesibilidad.')
story.append(PageBreak())
H('1. Objetivo y metodologia')
P('Se compara la diferenciacion cromatica estimada de cuatro tratamientos sobre escenas de baja iluminacion. Las comparaciones se realizan con las mismas seis regiones por escena (15 pares de regiones), utilizando CIEDE2000 (Delta E00) y simulaciones de protanopia y deuteranopia.')
tabla([{'tratamiento':'R','entrada':'GT / iluminacion normal','correccion':'Convencional'},
       {'tratamiento':'A','entrada':'Imagen original / poca luz','correccion':'Convencional'},
       {'tratamiento':'B','entrada':'CLAHE / poca luz mejorada','correccion':'Convencional'},
       {'tratamiento':'C','entrada':'Zero-DCE++ / poca luz mejorada','correccion':'Adaptativa'}])
P('En el codigo de evaluacion final, la correccion convencional se operacionaliza con las matrices originales y alfa fijo de 0.8; la adaptativa emplea alfa variable y matrices seleccionadas por tipo. Esta definicion debe coincidir con la metodologia escrita de la investigacion.')
P('Para comparar las cuatro fuentes, las imagenes R y A de 600 x 400 se recortaron a 600 x 396 desde la esquina superior izquierda, sin interpolacion, para coincidir con B y C. Se verifico que las regiones se mantuvieran dentro del area comun.')
P('La unidad estadistica es la escena (n=15); los 15 pares de regiones dentro de una escena se agregan antes de aplicar Wilcoxon. Los seis contrastes unilaterales se ajustan mediante Holm.')

H('2. Resultados finales R/A/B/C')
filas=leer_csv(FINAL/'resultados_120_escenas.csv')
pares=leer_csv(FINAL/'resultados_1800_pares.csv')
pruebas=leer_csv(FINAL/'pruebas_wilcoxon_holm.csv')
if filas:
    resumen=[];grupos={}
    for t in ('R','A','B','C'):
        grupos[t]={}
        for tipo in ('protanopia','deuteranopia'):
            vals=[numero(r.get('delta_e00_promedio')) for r in filas if r.get('tratamiento')==t and r.get('tipo')==tipo]
            vals=[x for x in vals if math.isfinite(x)]
            if vals:
                grupos[t][tipo]=float(np.mean(vals))
                resumen.append({'tratamiento':t,'tipo':tipo,'escenas':len(vals),'media_delta_e00':f'{np.mean(vals):.6f}','mediana_delta_e00':f'{np.median(vals):.6f}'})
    tabla(resumen)
    graf=FIG/'comparacion_RABC.png';graficar_barras(grupos,graf,'Diferenciacion cromatica promedio por tratamiento')
    imagen(graf,'Figura: promedios Delta E00 para las 15 escenas, por tipo de simulacion.')
    for tipo in ('protanopia','deuteranopia'):
        a,b,c,r=[grupos.get(t,{}).get(tipo,float('nan')) for t in ('A','B','C','R')]
        if all(math.isfinite(x) for x in (a,b,c,r)):
            P(f'{tipo.capitalize()}: C={c:.4f}, A={a:.4f}, B={b:.4f}, R={r:.4f}. C-A={c-a:+.4f}; C-B={c-b:+.4f}; R-C={r-c:+.4f}. Estos valores describen separacion cromatica calculada, no resultados de usuarios.')
else:P('No se encontro resultados_120_escenas.csv; no es posible reconstruir la tabla final.','NotaPropia')
H('2.1. Contrastes estadisticos')
if pruebas:
    cols=['tipo','contraste','n_escenas','diferencia_media','diferencia_mediana','p_unilateral','p_holm','significativo_0_05']
    tabla(pruebas,cols)
    P('Interpretacion: p ajustado inferior a 0.05 indica evidencia estadistica a favor del contraste unilateral especificado. La interpretacion se limita a la metrica computacional y al conjunto de escenas estudiado.')
else:P('No se encontro pruebas_wilcoxon_holm.csv.','NotaPropia')
H('2.2. Promedios por escena')
if filas:tabla(filas,['imagen','tipo','tratamiento','delta_e00_promedio'])
H('2.3. Registro completo de pares por tratamiento')
P(f'Registros encontrados: {len(pares)}. Se incluyen a continuacion los datos originales para permitir la trazabilidad.')
if pares:tabla(pares,['imagen','tipo','tratamiento','region_a','region_b','delta_e00'])

H('3. Evaluacion de seis matrices experimentales')
matdir=CROM/'evaluacion_matrices_15'
resumen_m=leer_csv(matdir/'resumen_6_matrices.csv')
conf=leer_csv(matdir/'evaluacion_90_configuraciones.csv')
matpares=leer_csv(matdir/'evaluacion_1350_pares.csv')
if resumen_m:
    tabla(resumen_m)
    P('Las seis configuraciones se evaluaron sobre imagenes mejoradas con Zero-DCE++. Su referencia en esta fase es la imagen mejorada simulada sin correccion; no debe confundirse con el tratamiento R del experimento final.')
    grupos_m={}
    for r in resumen_m:
        clave=r.get('matriz','');grupos_m.setdefault(clave,{})[r.get('tipo','')]=numero(r.get('cambio_delta_e_promedio'))
    graf=FIG/'cambios_matrices.png';graficar_barras(grupos_m,graf,'Cambio medio Delta E00 por matriz','Cambio Delta E00')
    imagen(graf,'Figura: cambio cromatico medio respecto a la referencia sin correccion en la evaluacion de matrices.')
else:P('No se encontro resumen_6_matrices.csv.','NotaPropia')
H('3.1. Resultados por escena y configuracion')
if conf:tabla(conf)
H('3.2. Registro de los 1350 pares de la evaluacion de matrices')
if matpares:tabla(matpares)

H('4. Seleccion y auditoria de regiones cromaticas')
regdir=CROM/'regiones_finales_15'
for titulo,archivo in [('Auditoria de 90 regiones','auditoria_final_90.csv'),('Comparacion de 225 pares','comparacion_final_225_pares.csv'),('Registro de cambios','registro_10_cambios.csv'),('Resumen por escena','resumen_final_15.csv')]:
    H(titulo,2)
    datos=leer_csv(regdir/archivo)
    if datos:
        P(f'{len(datos)} filas del archivo {archivo}.')
        tabla(datos)
    else:P(f'Archivo no encontrado o vacio: {archivo}','NotaPropia')

H('5. Evaluaciones de iluminacion y calidad de imagen')
P('Se incorporan automaticamente los CSV de evaluacion localizados en las carpetas resultados_ia y resultados_clahe. Las metricas PSNR y SSIM solo se interpretan si estan presentes en los datos originales.')
for carpeta in (BASE/'resultados_ia',BASE/'resultados_clahe'):
    if not carpeta.exists():continue
    csvs=sorted(carpeta.rglob('*.csv'))
    H(f'Resultados de {carpeta.name}',2)
    if not csvs:P('No se encontraron CSV en esta carpeta.','NotaPropia')
    for archivo in csvs:
        datos=leer_csv(archivo)
        H(str(archivo.relative_to(BASE)),2)
        if datos:
            P(f'{len(datos)} registros. Columnas: {", ".join(datos[0])}.')
            tabla(datos)
        else:P('CSV sin filas de datos.','NotaPropia')

H('6. Analisis de errores y diagnosticos')
analisis=CROM/'analisis_final'
for archivo in sorted(analisis.glob('*.csv')) if analisis.exists() else []:
    H(archivo.name,2)
    datos=leer_csv(archivo)
    if datos:tabla(datos)
for archivo in sorted(analisis.glob('*.txt')) if analisis.exists() else []:
    H(archivo.name,2)
    for linea in archivo.read_text(encoding='utf-8-sig',errors='replace').splitlines():
        if linea.strip():P(linea[:500])

H('7. Evidencias visuales de las 15 escenas')
P('Las figuras se incorporan desde los archivos PNG existentes. Las comparaciones visuales corresponden a las salidas del procesamiento y no sustituyen las pruebas estadisticas.')
# Preferimos las comparaciones finales y las regiones finales, evitando imagenes intermedias duplicadas.
compar=CROM/'comparaciones_finales_15'
regimgs=regdir
for escena in ESCENAS:
    H(f'Escena {escena}',2)
    posibles=[]
    for carpeta in (regimgs,compar):
        if carpeta.exists():
            posibles += sorted(p for p in carpeta.rglob('*.png') if p.stem.startswith(escena))
    # Incorporar todos los PNG relevantes de cada escena, evitando nombres repetidos exactos.
    vistos=set()
    for p in posibles:
        clave=(p.name,p.stat().st_size)
        if clave in vistos:continue
        vistos.add(clave)
        imagen(p,f'Escena {escena}: {p.name}')
    if not posibles:P('No se encontraron figuras de esta escena en las carpetas finales.','NotaPropia')

H('8. Anexos visuales adicionales de evaluaciones previas')
P('Se incorporan las imagenes PNG restantes de resultados_cromaticos que no se incluyeron antes. Se identifican como pruebas, diagnosticos o configuraciones previas segun su carpeta de origen. Esto puede aumentar considerablemente la extension del PDF.')
incluidos=set(inventario)
extra=sorted(CROM.rglob('*.png')) if CROM.exists() else []
extra=[p for p in extra if str(p.relative_to(BASE)) not in incluidos]
P(f'Imagenes adicionales encontradas: {len(extra)}.')
for i,p in enumerate(extra,1):
    if i==1 or (i-1)%25==0:H(f'Anexo visual adicional: bloque {(i-1)//25+1}',2)
    imagen(p,str(p.relative_to(BASE)),alto_max=15*cm)

H('9. Conclusiones y limitaciones')
if pruebas:
    sig=[r for r in pruebas if r.get('contraste') in ('C>A','C>B')]
    significativos=all(r.get('significativo_0_05','').upper()=='SI' for r in sig) and len(sig)==4
    if significativos:P('En las 15 escenas analizadas, los cuatro contrastes C>A y C>B fueron estadisticamente significativos tras el ajuste Holm. Esto respalda la mayor diferenciacion cromatica computacional del tratamiento C frente a A y B bajo las condiciones ensayadas.')
    else:P('Los contrastes C>A y C>B deben interpretarse individualmente segun sus p-valores ajustados; no todos cumplen necesariamente el criterio de significancia.')
P('Limitaciones: la simulacion de deficiencia cromatica no reemplaza pruebas con participantes; la metrica Delta E00 evalua separacion entre colores y no mide directamente reconocimiento, seguridad, legibilidad ni preferencia visual. La seleccion de matrices durante la experimentacion puede introducir sesgo de optimizacion; una validacion externa seria necesaria para generalizar.')
P('Recomendacion: verificar en el documento metodologico que el tratamiento convencional se defina como matriz original con alfa fijo 0.8 y que la seleccion de las matrices adaptativas se documente como etapa exploratoria.')
H('10. Inventario de evidencias utilizadas')
P(f'Imagenes incorporadas: {len(inventario)}. CSV de comparacion final: {len(filas)} promedios de escena y {len(pares)} pares. CSV de matrices: {len(conf)} configuraciones y {len(matpares)} pares.')
for nombre in inventario:P(nombre,'NotaPropia')

print('Construyendo PDF. La cantidad de anexos puede requerir varios minutos...',flush=True)
doc=SimpleDocTemplate(str(PDF),pagesize=(21*cm,29.7*cm),rightMargin=1.8*cm,leftMargin=1.8*cm,topMargin=1.8*cm,bottomMargin=1.8*cm,title='Reporte integral del prototipo de daltonismo con IA',author='Reporte generado automaticamente desde el proyecto')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(f'REPORTE GENERADO: {PDF}',flush=True)
print(f'Imagenes incorporadas: {len(inventario)}',flush=True)
print('Archivos originales sin modificar.',flush=True)
