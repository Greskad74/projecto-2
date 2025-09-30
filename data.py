import os
import cv2
import csv
import unicodedata

# 🔧 Renombra carpetas con caracteres especiales
def renombrar_carpetas(base_path):
    for root, dirs, files in os.walk(base_path, topdown=False):
        for name in dirs:
            nuevo_nombre = unicodedata.normalize('NFKD', name).encode('ASCII', 'ignore').decode('ASCII')
            if nuevo_nombre != name:
                original_path = os.path.join(root, name)
                nuevo_path = os.path.join(root, nuevo_nombre)
                os.rename(original_path, nuevo_path)
                print(f"Renombrado: {original_path} → {nuevo_path}")

# 🧠 Procesa una imagen: escala de grises + resize + vector
def procesar_imagen(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img_resize = cv2.resize(img, (64, 64))
    return img_resize.flatten() / 255.0

# 📦 Recorre el dataset y guarda en CSV
def procesar_directorio_y_guardar_csv(base_path, output_csv):
    with open(output_csv, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['clase'] + [f'pixel_{i}' for i in range(64*64)])

        for clase in os.listdir(base_path):
            clase_path = os.path.join(base_path, clase)
            if not os.path.isdir(clase_path):
                continue
            for img_file in os.listdir(clase_path):
                img_path = os.path.join(clase_path, img_file)
                vector = procesar_imagen(img_path)
                if vector is not None:
                    writer.writerow([clase] + vector.tolist())

# 🏁 Ejecuta todo
ruta_base = r'C:\Users\zayam\OneDrive\Escritorio\redes_neuronales\projecto 2\raw-img'
salida_csv = 'animales_grises.csv'

renombrar_carpetas(ruta_base)
procesar_directorio_y_guardar_csv(ruta_base, salida_csv)