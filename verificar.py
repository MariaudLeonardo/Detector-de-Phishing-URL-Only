"""Verificación cruzada del extractor.

Aplica extraer() a las URLs de phishing de PhiUSIIL (que sí traen texto) y compara
sus distribuciones con las filas de phishing de Tamal. Distribuciones parecidas indican
que el extractor calcula de forma compatible con el dataset de entrenamiento.

Uso: python verificar.py PhiUSIIL_Phishing_URL_Dataset.csv Dataset.csv
"""
import sys

import pandas as pd

from features import FEATURES, extraer

phi = pd.read_csv(sys.argv[1], usecols=["URL", "label"])
urls = phi.loc[phi["label"] == 0, "URL"].drop_duplicates()  # en PhiUSIIL, 0 = phishing
urls = urls[urls.str.len() <= 191]  # Tamal quitó valores atípicos; su URL más larga mide 191
nuestro = pd.DataFrame([extraer(u) for u in urls])[FEATURES]

tamal = pd.read_csv(sys.argv[2])
tamal = tamal.loc[tamal["Type"] == 1, FEATURES]

tabla = pd.DataFrame({
    "tamal_mediana": tamal.median(), "nuestro_mediana": nuestro.median(),
    "tamal_p90": tamal.quantile(0.9), "nuestro_p90": nuestro.quantile(0.9),
}).round(2)
print(f"URLs de phishing analizadas: {len(urls)} (PhiUSIIL) vs {len(tamal)} (Tamal)\n")
print(tabla.to_string())
print("\nRelación diagonales − path_length = 2:",
      f"Tamal {((tamal.number_of_slash_in_url - tamal.path_length) == 2).mean():.1%},",
      f"nuestro {((nuestro.number_of_slash_in_url - nuestro.path_length) == 2).mean():.1%}")
tabla.to_csv("verificacion.csv")
