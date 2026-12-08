"""Reporte compacto: 3 paginas A3 horizontales (resumen + 15 escenas por tipo)."""
from pathlib import Path
import csv
from collections import defaultdict
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.colors import HexColor, white
from reportlab.lib.utils import ImageReader
from PIL import Image

BASE = Path(__file__).resolve().parent
ORIGEN = BASE / 'resultados_cromaticos'
FINAL = ORIGEN / 'tratamientos_finales_RABC'
IMAGENES = ORIGEN / 'comparaciones_finales_15'
DESTINO = BASE / 'REPORTE_FINAL_AUTOMATICO' / 'Reporte_visual_compacto_15_escenas.pdf'
ESCENAS = ['00768','00780','00769','00740','00708','00777','00724','00718','00772','00696','00744','00756','00698','00751','00760']
TIPOS = ['protanopia','deuteranopia']
W,H = landscape(A3)
NAVY=HexColor('#13263D'); GREY=HexColor('#526274'); LIGHT=HexColor('#EDF2F6'); BLUE=HexColor('#1765B3')

def leer(ruta):
    if not ruta.is_file():
        raise FileNotFoundError(f'Falta el archivo requerido: {ruta}')
    with ruta.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def texto(c,x,y,s,size=10,color=NAVY,font='Helvetica'):
    c.setFillColor(color); c.setFont(font,size); c.drawString(x,y,str(s))

def imagen_ajustada(c,ruta,x,y,w,h):
    with Image.open(ruta) as im:
        iw,ih=im.size
    escala=min(w/iw,h/ih)
    ww,hh=iw*escala,ih*escala
    c.drawImage(ImageReader(str(ruta)),x+(w-ww)/2,y+(h-hh)/2,ww,hh,mask='auto')

def buscar_imagen(stem,tipo):
    candidatos=[IMAGENES/f'{stem}_{tipo}_comparacion.png', IMAGENES/f'{stem}_{tipo}.png']
    for p in candidatos:
        if p.is_file(): return p
    return None

def cabecera(c,titulo,subtitulo):
    c.setFillColor(NAVY); c.rect(0,H-75,W,75,fill=1,stroke=0)
    texto(c,35,H-37,titulo,20,white,'Helvetica-Bold')
    texto(c,35,H-57,subtitulo,10,white)

def pagina_resumen(c,datos,pruebas):
    cabecera(c,'REPORTE VISUAL | PROTOTIPO DE DALTONISMO CON IA','15 escenas  |  90 regiones  |  4 tratamientos  |  simulacion de protanopia y deuteranopia')
    texto(c,35,H-105,'Promedio de separacion cromatica (Delta E00)',16,NAVY,'Helvetica-Bold')
    texto(c,35,H-127,'R: GT + convencional    A: baja luz + convencional    B: CLAHE + convencional    C: Zero-DCE++ + adaptativa',10,GREY)
    medios={}
    for tipo in TIPOS:
        medios[tipo]={t:sum(datos[(e,tipo,t)] for e in ESCENAS)/15 for t in 'RABC'}
    y0=H-192; escala=16.5
    for k,t in enumerate('RABC'):
        yy=y0-k*95
        texto(c,35,yy+25,f'Tratamiento {t}',13,NAVY,'Helvetica-Bold')
        for j,tipo in enumerate(TIPOS):
            val=medios[tipo][t]
            y=yy-j*29
            c.setFillColor(HexColor('#2171B5') if j==0 else HexColor('#16A085'))
            c.roundRect(190,y, val*escala,19,4,fill=1,stroke=0)
            texto(c,195+val*escala,y+5,f'{val:.3f}',10,NAVY,'Helvetica-Bold')
            texto(c,104,y+5,'PROT' if j==0 else 'DEUT',9,GREY)
    x0=780
    texto(c,x0,H-172,'Wilcoxon + Holm (n=15 escenas)',13,NAVY,'Helvetica-Bold')
    for i,r in enumerate(pruebas):
        tipo=r['tipo'][:4].upper(); contraste=r['contraste']; p=r['p_holm']
        texto(c,x0,H-205-i*33,f'{tipo}   {contraste:>3}   p={p}',11,NAVY)
    texto(c,35,170,'Interpretacion',14,NAVY,'Helvetica-Bold')
    texto(c,35,146,'C supera A y B en separacion cromatica calculada para ambos tipos de simulacion.',11)
    texto(c,35,125,'Los seis contrastes reportados tienen p ajustado inferior a 0.05.',11)
    texto(c,35,102,'Limite: Delta E00 bajo simulacion NO demuestra mejora perceptual en personas.',11,GREY)
    texto(c,35,79,'Las paginas siguientes muestran las 15 comparaciones por tipo; los valores son especificos de cada escena.',10,GREY)
    texto(c,35,48,'Fuente: resultados_120_escenas.csv y pruebas_wilcoxon_holm.csv. No se alteran los datos originales.',9,GREY)
    c.showPage()

def pagina_escenas(c,tipo,datos):
    cabecera(c,f'15 ESCENAS | {tipo.upper()}','Cada recuadro: comparacion visual disponible + Delta E00 por tratamiento + interpretacion individual')
    margen=25; gapx=12; gapy=12; top=H-92; bottom=28
    cw=(W-2*margen-2*gapx)/3; ch=(top-bottom-4*gapy)/5
    faltan=[]
    for i,stem in enumerate(ESCENAS):
        col=i%3; fila=i//3
        x=margen+col*(cw+gapx); y=top-(fila+1)*ch-fila*gapy
        c.setFillColor(LIGHT); c.roundRect(x,y,cw,ch,8,fill=1,stroke=0)
        texto(c,x+10,y+ch-18,f'Escena {stem}',11,NAVY,'Helvetica-Bold')
        ruta=buscar_imagen(stem,tipo)
        if ruta:
            imagen_ajustada(c,ruta,x+8,y+51,cw-16,ch-76)
        else:
            faltan.append(stem)
            texto(c,x+12,y+ch/2,'Imagen no encontrada en comparaciones_finales_15',8,GREY)
        valores={t:datos[(stem,tipo,t)] for t in 'RABC'}
        texto(c,x+10,y+34,'  '.join(f'{t}: {valores[t]:.2f}' for t in 'RABC'),9,NAVY,'Helvetica-Bold')
        dca=valores['C']-valores['A']; dcb=valores['C']-valores['B']
        conclusion=f'C-A: {dca:+.2f}  |  C-B: {dcb:+.2f} Delta E00'
        texto(c,x+10,y+16,conclusion,9,BLUE)
    c.showPage()
    return faltan

def main():
    escenas=leer(FINAL/'resultados_120_escenas.csv')
    pruebas=leer(FINAL/'pruebas_wilcoxon_holm.csv')
    datos={(Path(r['imagen']).stem,r['tipo'],r['tratamiento']):float(r['delta_e00_promedio']) for r in escenas}
    ausentes=[(e,t,k) for e in ESCENAS for t in TIPOS for k in 'RABC' if (e,t,k) not in datos]
    if ausentes: raise ValueError(f'Faltan datos de escenas: {ausentes[:8]}')
    DESTINO.parent.mkdir(parents=True,exist_ok=True)
    c=canvas.Canvas(str(DESTINO),pagesize=(W,H),pageCompression=1)
    c.setTitle('Reporte visual compacto del prototipo - 15 escenas')
    pagina_resumen(c,datos,pruebas)
    faltantes={tipo:pagina_escenas(c,tipo,datos) for tipo in TIPOS}
    c.save()
    print(f'PDF creado: {DESTINO}')
    print('Paginas: 3 (1 resumen + 15 escenas de protanopia + 15 escenas de deuteranopia)')
    for tipo, faltan in faltantes.items():
        print(f'{tipo}: {15-len(faltan)}/15 imagenes encontradas')
        if faltan: print('Faltan:', ', '.join(faltan))

if __name__=='__main__': main()
