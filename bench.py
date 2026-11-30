"""Medición de latencia total (OE6). Con app.py corriendo: python bench.py

Mide de extremo a extremo (solicitud HTTP → respuesta) y guarda latencias.csv.
Para el servidor publicado: python bench.py https://.../predict latencias_render.csv
"""
import json
import statistics
import sys
import time
import urllib.request

import numpy as np

ENDPOINT = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5000/predict"
SALIDA = sys.argv[2] if len(sys.argv) > 2 else "latencias.csv"
CALENTAMIENTO, N = 50, 1000
URLS = [  # ejemplos fijos y ficticios; se alternan
    "https://www.ejemplo.com",
    "http://login.cuenta.pago-ejemplo.xyz/verificar.php?id=8841",
    "https://docs.ejemplo.org/guia/instalacion/windows",
    "http://192.168.10.5/banco/acceso/index.html?user=abc&token=12345",
    "https://tienda.ejemplo.mx/productos?categoria=libros&pagina=2",
]


def solicitud(url):
    req = urllib.request.Request(ENDPOINT, data=json.dumps({"url": url}).encode(),
                                 headers={"Content-Type": "application/json"})
    inicio = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        r.read()
    return (time.perf_counter() - inicio) * 1000


for i in range(CALENTAMIENTO):
    solicitud(URLS[i % len(URLS)])
t = np.array([solicitud(URLS[i % len(URLS)]) for i in range(N)])

rng = np.random.default_rng(42)
medias = [rng.choice(t, len(t)).mean() for _ in range(2000)]
ls = float(np.percentile(medias, 95))  # límite superior del IC unilateral al 95 %
np.savetxt(SALIDA, t, fmt="%.4f", header="latencia_ms", comments="")
print(f"Solicitudes: {N} (tras {CALENTAMIENTO} de calentamiento)")
print(f"Media: {t.mean():.2f} ms | Mediana: {statistics.median(t):.2f} ms | "
      f"P95: {np.percentile(t, 95):.2f} ms")
print(f"Límite superior IC 95 % de la media: {ls:.2f} ms → H2 {'respaldada' if ls < 210 else 'no respaldada'}")
