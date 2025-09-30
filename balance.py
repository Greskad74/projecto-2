from imblearn.under_sampling import RandomUnderSampler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import pandas as pd

# Cargar CSV
df = pd.read_csv('autos_procesados.csv', low_memory=False)

# Separar características y etiquetas
X = df.drop(columns=['marca', 'modelo']).values
y = df['marca'].values  # o usa 'modelo' si prefieres

# Codificar etiquetas
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Balancear con undersampling
rus = RandomUnderSampler(random_state=42)
X_bal, y_bal = rus.fit_resample(X, y_encoded)

# Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X_bal, y_bal, test_size=0.2, random_state=42)

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report

modelo = MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', solver='adam', max_iter=200)
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
print(classification_report(y_test, y_pred, target_names=encoder.classes_))