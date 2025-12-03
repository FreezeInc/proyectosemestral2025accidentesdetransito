# Librerias importadas
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Dataset
df = pd.read_csv("US_Accidents_sample.csv")  # Subconjunto pequeño
print("Tamaño del dataset:", df.shape)

# Variables
features = ['Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Wind_Speed(mph)', 'Sunrise_Sunset']
target = 'Severity'

# Limpieza básica: eliminamos los nulos y codificamos las variables
df = df.dropna(subset=features + [target])
df['Sunrise_Sunset'] = df['Sunrise_Sunset'].map({'Day': 0, 'Night': 1})

X = df[features]
y = (df[target] > 2).astype(int)   # 1 = alto riesgo, 0 = bajo riesgo

# División de datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Escalado de características
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Implementando el modelo de regresión logística
model = LogisticRegression(max_iter=500)
model.fit(X_train_scaled, y_train)

# Evaluación preliminar
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print("Exactitud inicial:", acc)
print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred))
print("Reporte de clasificación:\n", classification_report(y_test, y_pred))

# Aqui se guarda el modelo 
import joblib
joblib.dump(model, "modelo_accidentes.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Modelo guardado correctamente")
