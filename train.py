"""Entrena y evalúa el clasificador (OE1, OE3 y OE4).

Uso: python train.py Dataset.csv
Genera modelo.joblib y metricas.json. El conjunto de prueba se usa una sola vez, al final.
"""
import json
import sys
from functools import partial

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES

SEMILLA, POR_CLASE, UMBRAL = 42, 30_000, 0.5

# OE1: limpieza y muestra balanceada
d = pd.read_csv(sys.argv[1])[FEATURES + ["Type"]].drop_duplicates()
contradictorios = d.groupby(FEATURES)["Type"].transform("nunique") > 1
d = d[~contradictorios]
print(f"Registros únicos y consistentes: {len(d)} {d['Type'].value_counts().to_dict()}")
d = d.groupby("Type").sample(POR_CLASE, random_state=SEMILLA)
X_tr, X_te, y_tr, y_te = train_test_split(d[FEATURES], d["Type"], test_size=0.2,
                                          stratify=d["Type"], random_state=SEMILLA)

# OE3: selección por información mutua y ajuste de C, todo dentro de cada pliegue
pipe = Pipeline([
    ("escalado", StandardScaler()),
    ("seleccion", SelectKBest(partial(mutual_info_classif, random_state=SEMILLA), k=15)),
    ("modelo", LogisticRegression(max_iter=1000)),
], memory=".cache")  # reutiliza escalado e información mutua entre valores de C
busqueda = GridSearchCV(pipe, {"modelo__C": np.logspace(-3, 2, 6)}, scoring="f1",
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA), n_jobs=-1)
busqueda.fit(X_tr, y_tr)
modelo = busqueda.best_estimator_

# OE4: evaluación única en prueba
p = modelo.predict_proba(X_te)[:, 1]
pred = (p >= UMBRAL).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
rng = np.random.default_rng(SEMILLA)
y, n = y_te.to_numpy(), len(y_te)
f1_boot = [f1_score(y[i], pred[i]) for i in (rng.integers(0, n, n) for _ in range(2000))]
li_f1 = float(np.percentile(f1_boot, 5))  # límite inferior del IC unilateral al 95 %

sel = modelo.named_steps["seleccion"].get_support()
metricas = {
    "registros": {"entrenamiento": len(X_tr), "prueba": len(X_te)},
    "C": float(busqueda.best_params_["modelo__C"]), "f1_validacion_cruzada": busqueda.best_score_,
    "umbral": UMBRAL,
    "f1": f1_score(y_te, pred), "precision": precision_score(y_te, pred),
    "recall": recall_score(y_te, pred), "exactitud": accuracy_score(y_te, pred),
    "auc": roc_auc_score(y_te, p), "fpr": fp / (fp + tn), "fnr": fn / (fn + tp),
    "matriz_confusion": {"tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)},
    "f1_ic95_limite_inferior": li_f1, "h1_respaldada": li_f1 >= 0.95,
    "coeficientes": dict(zip(np.array(FEATURES)[sel], modelo.named_steps["modelo"].coef_[0].round(4))),
    "intercepto": float(modelo.named_steps["modelo"].intercept_[0]),
}
joblib.dump(modelo, "modelo.joblib")
with open("metricas.json", "w", encoding="utf-8") as f:
    json.dump(metricas, f, indent=2, ensure_ascii=False, default=float)
print(json.dumps(metricas, indent=2, ensure_ascii=False, default=float))
