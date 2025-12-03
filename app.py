# app.py (versión Avance 2)
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import joblib
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from werkzeug.utils import secure_filename

BASE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE, "mlp_model.h5")   # MLP si ya lo entrenaste
SCALER_PATH = os.path.join(BASE, "scaler.pkl")

UPLOAD_FOLDER = os.path.join(BASE, "uploads")
STATIC_FOLDER = os.path.join(BASE, "static")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

app = Flask(__name__, static_folder=STATIC_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXT = {'csv'}

# Cargar modelo y scaler (si existen)
mlp_model = None
scaler = None
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    mlp_model = joblib.load(SCALER_PATH)  # scaler saved with joblib
    # For Keras model, load with tensorflow
    import tensorflow as tf
    mlp_model_keras = tf.keras.models.load_model(MODEL_PATH)
    model_type = 'keras_mlp'
else:
    mlp_model_keras = None
    model_type = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Input manual
    try:
        temperature = float(request.form.get("temperature", 60))
        humidity = float(request.form.get("humidity", 50))
        visibility = float(request.form.get("visibility", 10))
        wind_speed = float(request.form.get("wind_speed", 5))
        sunrise_sunset = 0 if request.form.get("sunrise_sunset", 'Day') == 'Day' else 1
        x = np.array([[temperature, humidity, visibility, wind_speed, sunrise_sunset]])
    except Exception as e:
        return render_template("result.html", error=f"Entrada inválida: {e}")

    if mlp_model_keras is None or mlp_model is None:
        return render_template("result.html", error="Modelo no disponible. Entrena el modelo primero (train_mlp.py)")

    # Escalar y predecir
    x_scaled = mlp_model.transform(x)
    prob = mlp_model_keras.predict(x_scaled)[0][0]
    riesgo = "ALTO" if prob >= 0.5 else "BAJO"

    # generar gráfico de barra simple
    fig, ax = plt.subplots(figsize=(4,2))
    ax.bar(['Bajo','Alto'], [1-prob, prob])
    ax.set_ylim(0,1)
    plot_path = os.path.join(app.static_folder, "pred_plot.png")
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)

    return render_template("result.html", prob=round(prob*100,2), riesgo=riesgo, plot_url=url_for('static', filename='pred_plot.png'))


@app.route("/upload", methods=["POST"])
def upload():
    if 'file' not in request.files:
        return redirect(url_for('index'))
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(path)
        # Procesar CSV
        df = pd.read_csv(path)
        # Se espera que el CSV tenga las columnas requeridas
        needed = ['Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Wind_Speed(mph)', 'Sunrise_Sunset']
        if not all(c in df.columns for c in needed):
            return render_template("result.html", error=f"CSV no contiene las columnas necesarias: {needed}")
        df = df.dropna(subset=needed)
        df['Sunrise_Sunset'] = df['Sunrise_Sunset'].map({'Day':0, 'Night':1})
        X = df[needed].values
        X_scaled = mlp_model.transform(X)
        probs = mlp_model_keras.predict(X_scaled).ravel()
        df['prob_riesgo'] = probs
        df['riesgo'] = np.where(df['prob_riesgo']>=0.5, 'ALTO', 'BAJO')
        # resumen simple
        pct_alto = (df['riesgo']=='ALTO').mean() * 100

        # guardar gráfico de distribución
        fig, ax = plt.subplots(figsize=(5,3))
        ax.hist(probs, bins=20)
        ax.set_title('Distribución de Probabilidades')
        plot_path = os.path.join(app.static_folder, "batch_hist.png")
        fig.tight_layout()
        fig.savefig(plot_path)
        plt.close(fig)

        return render_template("result.html", batch=True, pct_alto=round(pct_alto,2), plot_url=url_for('static', filename='batch_hist.png'))
    else:
        return redirect(url_for('index'))


if __name__ == "__main__":
    app.run(debug=True)