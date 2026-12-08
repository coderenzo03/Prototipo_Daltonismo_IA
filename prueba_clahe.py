from pathlib import Path
import time

import cv2

# Carpeta principal del proyecto
BASE = Path(__file__).resolve().parent

# Imagen de prueba
NOMBRE_IMAGEN = "126_0_.png"

imagen_path = (
    BASE / "Zero-DCE_extension" / "Zero-DCE++"
    / "data" / "test_data" / "real" / NOMBRE_IMAGEN
)

# Carpeta donde guardaremos los resultados
resultados = BASE / "resultados"
resultados.mkdir(exist_ok=True)

# Comprobar que la imagen existe
if not imagen_path.is_file():
    raise FileNotFoundError(
        f"No se encontró la imagen: {imagen_path}"
    )

# Cargar imagen original
imagen = cv2.imread(str(imagen_path))

if imagen is None:
    raise ValueError("No se pudo abrir la imagen.")

# Iniciar medición de tiempo
inicio = time.perf_counter()

# Convertir imagen al espacio LAB
lab = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB)

# Separar luminosidad y canales de color
l, a, b = cv2.split(lab)

# Crear CLAHE
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

# Mejorar el canal de luminosidad
l_mejorado = clahe.apply(l)

# Reconstruir imagen
lab_mejorado = cv2.merge(
    (l_mejorado, a, b)
)

imagen_mejorada = cv2.cvtColor(
    lab_mejorado,
    cv2.COLOR_LAB2BGR
)

# Finalizar medición
tiempo = time.perf_counter() - inicio

# Guardar resultado
ruta_salida = resultados / "126_0__clahe.png"

cv2.imwrite(
    str(ruta_salida),
    imagen_mejorada
)

print("PROCESAMIENTO CLAHE COMPLETADO")
print(f"Imagen: {NOMBRE_IMAGEN}")
print(f"Tiempo: {tiempo:.3f} segundos")
print(f"Resultado guardado en: {ruta_salida}")
