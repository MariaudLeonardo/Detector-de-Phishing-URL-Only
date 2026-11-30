"""Pruebas del prototipo publicado (Render). Uso: python probar_render.py [URL_BASE]

1. Arranque en frío: tiempo de la primera solicitud (deja la app 15+ min sin uso antes).
2. Funcionamiento: la página carga y el endpoint /predict responde.
3. Consistencia: la probabilidad del servidor es igual a la del modelo local.
4. Validación: las entradas inválidas devuelven 400.
Guarda pruebas_render.json.
"""
import json
import sys
import time
import urllib.error
import urllib.request

import joblib
import pandas as pd

from features import FEATURES, extraer

BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://detector-de-phishing-url-only.onrender.com").rstrip("/")
modelo = joblib.load("modelo.joblib")

URLS = [  # ficticias, de distintos tipos
    "https://www.ejemplo.com",
    "http://login.cuenta.pago-ejemplo.xyz/verificar.php?id=8841",
    "https://docs.ejemplo.org/guia/instalacion/windows",
    "http://192.168.10.5/banco/acceso/index.html?user=abc&token=12345",
    "https://tienda.ejemplo.mx/productos?categoria=libros&pagina=2",
    "https://secure-update.cuenta-ejemplo.com.verificacion.top/login",
    "http://ejemplo.net/a_b-c/d@e/f.html?x=1&y=2&z=3",
    "https://sub1.sub2.sub3.ejemplo.co/inicio",
    "https://ejemplo.edu.mx",
    "http://paypa1-ejemplo.info/signin/confirm/account/update?session=a9f8e7d6c5",
]
INVALIDAS = {
    "sin esquema": "www.ejemplo.com",
    "esquema ftp": "ftp://ejemplo.com/archivo",
    "vacía": "",
    "demasiado larga": "https://ejemplo.com/" + "a" * 2100,
}


def pedir(ruta, cuerpo=None):
    datos = None if cuerpo is None else (cuerpo if isinstance(cuerpo, bytes) else json.dumps(cuerpo).encode())
    req = urllib.request.Request(BASE + ruta, data=datos, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            codigo, texto = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        codigo, texto = e.code, e.read().decode()
    return codigo, texto, (time.perf_counter() - t0) * 1000


def local(url):
    return round(float(modelo.predict_proba(pd.DataFrame([extraer(url)])[FEATURES])[0, 1]), 4)


res = {"base": BASE, "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}

codigo, texto, ms = pedir("/")
res["arranque"] = {"codigo": codigo, "ms": round(ms, 1), "pagina_ok": codigo == 200 and "Analizar" in texto}
codigo, texto, ms = pedir("/")
res["segunda_carga_ms"] = round(ms, 1)

res["consistencia"] = []
for u in URLS:
    codigo, texto, _ = pedir("/predict", {"url": u})
    remoto = json.loads(texto).get("probabilidad") if codigo == 200 else None
    res["consistencia"].append({"url": u, "codigo": codigo, "render": remoto, "local": local(u),
                                "igual": remoto is not None and abs(remoto - local(u)) < 1e-4})

res["validacion"] = []
for nombre, u in INVALIDAS.items():
    codigo, _, _ = pedir("/predict", {"url": u})
    res["validacion"].append({"caso": nombre, "codigo": codigo, "ok": codigo == 400})
codigo, _, _ = pedir("/predict", b"esto no es json")
res["validacion"].append({"caso": "cuerpo no JSON", "codigo": codigo, "ok": codigo == 400})

iguales = sum(c["igual"] for c in res["consistencia"])
validas = sum(v["ok"] for v in res["validacion"])
res["resumen"] = {"consistencia": f"{iguales}/{len(URLS)}", "validacion": f"{validas}/{len(res['validacion'])}"}
with open("pruebas_render.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)

print(f"Primera solicitud (arranque): {res['arranque']['ms']:.0f} ms | segunda: {res['segunda_carga_ms']:.0f} ms")
print(f"Página carga: {'sí' if res['arranque']['pagina_ok'] else 'NO'}")
print(f"Probabilidades iguales al modelo local: {res['resumen']['consistencia']}")
print(f"Entradas inválidas rechazadas con 400: {res['resumen']['validacion']}")
print("Resultados guardados en pruebas_render.json")
