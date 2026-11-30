"""Prototipo web del detector (OE5). Uso: python app.py  →  http://127.0.0.1:5000"""
from urllib.parse import urlparse

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template_string, request

from features import FEATURES, extraer

UMBRAL = 0.5
modelo = joblib.load("modelo.joblib")  # se carga una sola vez, al iniciar
app = Flask(__name__)

PAGINA = """<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Detector de URLs de phishing</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:640px;margin:48px auto;padding:0 16px;color:#1a1a1a}
 h1{color:#1B396A;font-size:1.6rem} label{font-weight:600}
 input{width:100%;padding:10px;font-size:1rem;margin:8px 0;box-sizing:border-box}
 button{background:#1B396A;color:#fff;border:0;padding:10px 20px;font-size:1rem;border-radius:6px;cursor:pointer}
 .r{margin-top:24px;padding:16px;border-radius:8px;border-left:6px solid #1B396A;background:#eef1f6}
 .phishing{border-color:#a12a2a;background:#f8eaea} .error{border-color:#807E82;background:#f3f3f3}
 small{color:#555}
</style></head><body>
<h1>Detector de URLs potencialmente de phishing</h1>
<form method="post"><label for="url">URL a revisar</label>
<input id="url" name="url" value="{{ url }}" placeholder="https://ejemplo.com/ruta" required>
<button type="submit">Analizar</button></form>
{% if error %}<div class="r error" role="alert">{{ error }}</div>{% endif %}
{% if r %}<div class="r {{ 'phishing' if r.clase == 'potencialmente phishing' else '' }}" role="status">
 <strong>{{ r.clase | capitalize }}</strong><br>Probabilidad de phishing: {{ '%.1f' % (r.probabilidad * 100) }} %</div>{% endif %}
<p><small>Analiza solo el texto de la URL, sin visitar el sitio. Es una estimación de riesgo, no una certeza.</small></p>
</body></html>"""


def clasificar(url):
    """Valida la URL y devuelve (resultado, error)."""
    url = (url or "").strip()
    if len(url) > 2048:
        return None, "La URL es demasiado larga (máximo 2048 caracteres)."
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.netloc:
        return None, "Escribe una URL completa que empiece con http:// o https://"
    prob = float(modelo.predict_proba(pd.DataFrame([extraer(url)])[FEATURES])[0, 1])
    clase = "potencialmente phishing" if prob >= UMBRAL else "potencialmente legítima"
    return {"clase": clase, "probabilidad": round(prob, 4)}, None


@app.route("/", methods=["GET", "POST"])
def inicio():
    url = request.form.get("url", "")
    r, error = clasificar(url) if request.method == "POST" else (None, None)
    return render_template_string(PAGINA, url=url, r=r, error=error)


@app.post("/predict")
def predict():
    datos = request.get_json(silent=True) or {}
    r, error = clasificar(datos.get("url"))
    return (jsonify(error=error), 400) if error else jsonify(r)


if __name__ == "__main__":
    app.run()
