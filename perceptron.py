import pandas as pd
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# 📥 Cargar CSV
df = pd.read_csv('animales_grises.csv')
X = df.drop(columns=['clase']).values
y = df['clase'].values

# 🔠 Codificar etiquetas
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# 📊 Escalar características
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 🔀 Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

# ⚖️ Balancear clases con SMOTE
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# 🧠 Entrenar perceptrón multicapa profundo
modelo = MLPClassifier(hidden_layer_sizes=(256, 128, 64), activation='relu', solver='adam', max_iter=400)
modelo.fit(X_train_bal, y_train_bal)

# 📈 Evaluar rendimiento
y_pred = modelo.predict(X_test)
print("\n🔍 Reporte de clasificación:\n")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# 📊 Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.title('Matriz de Confusión - Clasificación de Animales')
plt.xlabel('Predicción')
plt.ylabel('Real')
plt.tight_layout()
plt.show()

# 🖼️ Función para predecir una imagen nueva
def procesar_imagen(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img_resize = cv2.resize(img, (64, 64))
    vector = img_resize.flatten() / 255.0
    return scaler.transform([vector])  # aplicar mismo escalado

def predecir_imagen(path):
    vector = procesar_imagen(path)
    if vector is None:
        print("⚠️ Imagen no válida.")
        return
    pred = modelo.predict(vector)[0]
    print(f"✅ Predicción: {encoder.inverse_transform([pred])[0]}")

# 🐾 Exportar errores de clasificación
def exportar_errores(X_test, y_test, y_pred, output_folder='errores'):
    os.makedirs(output_folder, exist_ok=True)
    errores = np.where(y_test != y_pred)[0]
    for i in errores[:50]:  # exportar hasta 50 errores
        img_vector = scaler.inverse_transform([X_test[i]])[0]
        img = (img_vector.reshape(64, 64) * 255).clip(0, 255).astype(np.uint8)
        real = encoder.inverse_transform([y_test[i]])[0]
        pred = encoder.inverse_transform([y_pred[i]])[0]
        filename = f"{i}_{real}_vs_{pred}.png"
        cv2.imwrite(os.path.join(output_folder, filename), img)
    print(f"🖼️ Exportados {len(errores[:50])} errores a la carpeta '{output_folder}'")

# 🏁 Ejecutar exportación de errores
exportar_errores(X_test, y_test, y_pred)