# Detector de URLs potencialmente de phishing

Prototipo del proyecto de Taller de Investigación II: regresión logística sobre
características léxicas de la URL (dataset de Tamal et al., 2024).

## Archivos

| Archivo | Para qué sirve |
|---|---|
| `features.py` | Extrae las 17 características de una URL. Lo usan el entrenamiento y la web. |
| `test_features.py` | Comprueba el extractor con una URL contada a mano. |
| `verificar.py` | Compara el extractor con el dataset usando URLs reales de PhiUSIIL. |
| `train.py` | Limpieza, muestra de 60,000, partición 80/20, información mutua, C por validación cruzada y evaluación (OE1, OE3, OE4). |
| `app.py` | Aplicación web con Flask (OE5). |
| `bench.py` | Medición de latencia (OE6). |

## Instalación en Windows (una sola vez)

Necesitas Python 3.11 o más reciente (<https://www.python.org/downloads/>; al instalar,
marca "Add python.exe to PATH"). En una terminal (PowerShell), dentro de esta carpeta:

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Si PowerShell no deja activar el entorno, ejecuta antes:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Copia a esta carpeta `Dataset.csv` (Tamal) y `PhiUSIIL_Phishing_URL_Dataset.csv`.

## Uso (siempre con el entorno activado)

```
python test_features.py
python verificar.py PhiUSIIL_Phishing_URL_Dataset.csv Dataset.csv
python train.py Dataset.csv
python app.py
```

Con `app.py` corriendo, abre <http://127.0.0.1:5000> en el navegador.
Para medir la latencia, abre **otra** terminal (activa el entorno) y ejecuta `python bench.py`.
Cierra otros programas pesados mientras mides, y mide siempre en la misma computadora.

## Resultados que genera

- `metricas.json`: F1, precisión, recall, exactitud, AUC, FPR, FNR, matriz de confusión,
  intervalo bootstrap del F1, C elegido, características seleccionadas y coeficientes.
- `latencias.csv`: las 1,000 mediciones de tiempo en milisegundos.
- `verificacion.csv`: la comparación de distribuciones del extractor.
- `modelo.joblib`: el modelo entrenado que usa `app.py`.

## Limitación

El dataset no incluye las URLs originales, solo sus características. Las definiciones del
extractor se dedujeron del propio CSV, porque el artículo no las detalla. Por eso el
comportamiento del prototipo con URLs reales puede diferir del F1 medido en el conjunto de prueba.
