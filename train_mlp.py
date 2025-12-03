"""
Entrenamiento preliminar de un MLP para clasificar riesgo de accidente

"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# Rutas
BASE = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE, "US_Accidents_sample.csv")
MODEL_OUT = os.path.join(BASE, "mlp_model.h5")
SCALER_OUT = os.path.join(BASE, "scaler.pkl")

# 1) Cargar y preprocesar
df = pd.read_csv(DATA_PATH)
# Selección de features (las mismas que usaste antes o ampliadas)
features = ['Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Wind_Speed(mph)', 'Sunrise_Sunset']
df = df.dropna(subset=features + ['Severity']).copy()
df['Sunrise_Sunset'] = df['Sunrise_Sunset'].map({'Day': 0, 'Night': 1})

X = df[features].values
y = (df['Severity'] > 2).astype(int).values  # 1=alto riesgo, 0=bajo

# División y escalado
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Guardar scaler
joblib.dump(scaler, SCALER_OUT)

# 2) Arquitectura del MLP (simple, preliminar)
# Arquitectura:
# Input -> Dense(64, relu) -> Dropout(0.2) -> Dense(32, relu) -> Dense(1, sigmoid)

tf.random.set_seed(42)
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Hiperparámetros
learning_rate = 1e-3
batch_size = 64
epochs = 50

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Early stopping para evitar sobreajuste
es = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)

# Entrenamiento (con class_weight para intentar mitigar desbalance)
# calcular class_weight sencillo
from sklearn.utils.class_weight import compute_class_weight
classes = np.unique(y_train)
class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
class_weight = {i: w for i, w in zip(classes, class_weights)}

history = model.fit(X_train, y_train,
                    validation_split=0.15,
                    epochs=epochs,
                    batch_size=batch_size,
                    callbacks=[es],
                    class_weight=class_weight,
                    verbose=2)

# Guardar modelo Keras
model.save(MODEL_OUT)
print("Modelo MLP guardado en", MODEL_OUT)

# Evaluación preliminar
y_prob = model.predict(X_test).ravel()
y_pred = (y_prob >= 0.5).astype(int)

print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred))
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred))