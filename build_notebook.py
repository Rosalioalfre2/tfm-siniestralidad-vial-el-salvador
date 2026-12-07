"""Genera experimentos.ipynb (Entrega 3). Ejecutar: python build_notebook.py && jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=-1 experimentos.ipynb"""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""# TFM: comparativa de modelos para la siniestralidad vial en El Salvador
Entrega 3 (borrador final). Respecto a la Entrega 2: periodo de estudio cerrado en datos consolidados (2024-2025), ajuste de hiperparámetros con validación cruzada temporal, varias semillas, criterio de decisión y umbral para la clase «fallecido», pruebas estadísticas entre modelos, red LSTM para el pronóstico y contraste de las explicaciones que en la Entrega 2 eran hipótesis.
Los datos (`datos/*.csv`) son una extracción anonimizada de la base de la PNC consolidada por el ONASEVI (`extraer_datos.py`): sin nombres, DUI, placas ni direcciones, con el identificador de inspección convertido en un hash.""")

md("## 1. Configuración y carga de datos")
code("""
import json, os, warnings, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
RAPIDO = os.environ.get("RAPIDO") == "1"          # prueba rápida del cuaderno; la entrega se ejecuta sin esta variable
SEEDS = [42] if RAPIDO else [42, 43, 44, 45, 46]
SEED = SEEDS[0]
NJ = 16
np.random.seed(SEED)
HERE = Path(".")
FIG, RES = HERE / "figuras", HERE / "resultados"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
INFO = {"seeds": SEEDS}   # cifras que luego lee el generador del Word
FIN_ESTUDIO = pd.Timestamp("2025-12-31")

sin_all = pd.read_csv("datos/siniestros.csv", parse_dates=["Fecha_Accidente"], low_memory=False)
fall = pd.read_csv("datos/fallecidos.csv", parse_dates=["FechaAccidente", "FechaMuerte"])
per = pd.read_csv("datos/personas.csv", parse_dates=["Fecha_Accidente"])
sin_all["Tipo_Daño"] = sin_all["Tipo_Daño"].str.strip().str.upper()
print(sin_all.shape, per.shape, fall.shape)
print(sin_all.Fecha_Accidente.min().date(), "->", sin_all.Fecha_Accidente.max().date())
""")

md("""## 2. Consolidación de los datos y periodo de estudio
La Entrega 2 detectó que, al partir en el tiempo, los siniestros con lesionados pasaban del 45 % en entrenamiento al 74 % en prueba. Aquí se examina la composición mensual de toda la extracción (hasta diciembre de 2026) para decidir hasta qué fecha los datos están consolidados.""")
code("""
sin_all["mat"] = sin_all["Tipo_Daño"].isin(["MATERIALES LEVES", "MATERIALES CONSIDERABLES"])
m = sin_all[sin_all["Tipo_Daño"] != "SOBREAVERIGUAR"].copy()
m["clase"] = np.select([m.mat, m["Tipo_Daño"] == "PERSONALES"], ["Materiales", "Lesionados"], "Fallecido")
m["mes"] = m.Fecha_Accidente.dt.to_period("M")
mm = m.groupby(["mes", "clase"]).size().unstack(fill_value=0)[["Materiales", "Lesionados", "Fallecido"]]
mm = mm[mm.index < "2026-12"]                     # diciembre de 2026 solo tiene 2 días
mm["Total"] = mm.sum(1); mm["% materiales"] = (100 * mm.Materiales / mm.Total).round(1)
mm.to_csv(RES / "composicion_mensual.csv")
display(mm.loc["2025-09":"2026-11"])
ref = mm.loc["2024-01":"2025-12"]
INFO["consol"] = {
    "mat_pct_2024_25_min": float(ref["% materiales"].min()), "mat_pct_2024_25_max": float(ref["% materiales"].max()),
    "mat_pct_2024_25": float(100 * ref.Materiales.sum() / ref.Total.sum()),
    "mat_media_mes_2025": float(mm.loc["2025-01":"2025-12", "Materiales"].mean()),
    "mat_media_mes_2026_2": float(mm.loc["2026-02":"2026-11", "Materiales"].mean()),
    "les_media_mes_2025": float(mm.loc["2025-01":"2025-12", "Lesionados"].mean()),
    "les_media_mes_2026_2": float(mm.loc["2026-02":"2026-11", "Lesionados"].mean()),
    "fall_media_mes_2025": float(mm.loc["2025-01":"2025-12", "Fallecido"].mean()),
    "fall_media_mes_2026_2": float(mm.loc["2026-02":"2026-11", "Fallecido"].mean()),
    "mat_pct_2026_1": float(mm.loc["2026-01", "% materiales"]), "mat_pct_2026_2": float(mm.loc["2026-02", "% materiales"]),
    "mat_pct_2026_11": float(mm.loc["2026-11", "% materiales"]),
    "total_extraccion": int(len(sin_all)), "fecha_max_extraccion": str(sin_all.Fecha_Accidente.max().date()),
}
print(INFO["consol"])
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9))
x = [str(i) for i in mm.index]
for c, col in zip(["Materiales", "Lesionados", "Fallecido"], ["#0098CD", "#104862", "#c0392b"]):
    axs[0].plot(x, mm[c], marker="o", ms=2.5, lw=1, color=col, label=c)
axs[0].set_ylabel("Siniestros por mes"); axs[0].legend(frameon=False, fontsize=7)
axs[1].plot(x, mm["% materiales"], marker="o", ms=2.5, lw=1, color="#0098CD"); axs[1].set_ylabel("% solo daños materiales")
for a in axs:
    a.axvline(x.index("2025-12") + .5, color="gray", ls="--", lw=.8)
    a.set_xticks(range(0, len(x), 4), [x[i] for i in range(0, len(x), 4)], rotation=45, ha="right", fontsize=6)
axs[1].text(x.index("2025-12") + .8, 38, "fin del periodo\\nde estudio", fontsize=6.5, color="gray")
fig.tight_layout(); fig.savefig(FIG / "consolidacion_mensual.png"); plt.close(fig)
""")
code("""
# Periodo de estudio: 2024-01-01 a 2025-12-31. Los siniestros de 2026 se conservan solo para el análisis de sensibilidad.
sin = sin_all[sin_all.Fecha_Accidente <= FIN_ESTUDIO].copy()
fuera = sin_all[sin_all.Fecha_Accidente > FIN_ESTUDIO]
vc = sin["Tipo_Daño"].value_counts()
display(pd.DataFrame({"n": vc, "%": (100 * vc / vc.sum()).round(1)}))
INFO["n_siniestros"] = int(len(sin)); INFO["n_fuera"] = int(len(fuera))
INFO["tipo_dano"] = {k: int(v) for k, v in vc.items()}
INFO["fecha_min"], INFO["fecha_max"] = str(sin.Fecha_Accidente.min().date()), str(sin.Fecha_Accidente.max().date())
INFO["siniestros_por_anio"] = {int(k): int(v) for k, v in sin.groupby(sin.Fecha_Accidente.dt.year).size().items()}
vacio = sin.isna().mean().mul(100).round(1)
INFO["ausentes_top"] = vacio.sort_values(ascending=False).head(8).to_dict()
print(INFO["n_siniestros"], INFO["siniestros_por_anio"], INFO["ausentes_top"])
pr = per[per.Fecha_Accidente <= FIN_ESTUDIO].Resultado.fillna("SIN DATO").str.upper().value_counts()
INFO["personas_total"] = int(pr.sum()); INFO["personas_resultado"] = {k: int(v) for k, v in pr.items()}
""")

md("## 3. Clasificación de la gravedad")
md("""### 3.1 Variable objetivo, variables predictoras y partición
Tres clases: *materiales* (leves y considerables), *lesionados* (daños personales) y *fallecido*. Se excluyen los casos «SOBREAVERIGUAR». Se mantienen las mismas variables de la Entrega 2 (las conocidas en el lugar del siniestro; se excluyen el resultado de las personas, el tipo de daño y *Responsable_Detenido*). Partición temporal 80/20 dentro del periodo consolidado. Para elegir el umbral de decisión se reserva, dentro del entrenamiento, el último 20 % como validación.""")
code("""
d = sin[sin["Tipo_Daño"] != "SOBREAVERIGUAR"].copy()
d["y"] = d["Tipo_Daño"].map({"MATERIALES LEVES": 0, "MATERIALES CONSIDERABLES": 0, "PERSONALES": 1, "FALLECIDO": 2})
CLASES = ["Materiales", "Lesionados", "Fallecido"]
def preparar(d):
    d = d.copy()
    d["hora"] = pd.to_numeric(d.Hora_Accidente.astype(str).str.extract(r"^(\\d{1,2})")[0], errors="coerce")
    d["mes"] = d.Fecha_Accidente.dt.month
    d["dia_semana"] = d.Fecha_Accidente.dt.dayofweek
    d["fin_semana"] = (d.dia_semana >= 5).astype(int)
    d["edad_resp"] = pd.to_numeric(d.Edad_Responsable, errors="coerce").where(lambda s: s.between(15, 95))
    d["antig_veh"] = (d.Fecha_Accidente.dt.year - pd.to_numeric(d.Anio_Vehiculo_Responsable, errors="coerce")).where(lambda s: s.between(0, 60))
    d["alcohol"] = pd.to_numeric(d.Grados_Alcohol, errors="coerce").where(lambda s: s.between(0, 5))
    d["alcohol_pos"] = (d.alcohol.fillna(0) > 0).astype(int)
    d[CAT] = d[CAT].fillna("SIN DATO").astype(str)
    return d.sort_values("Fecha_Accidente").reset_index(drop=True)
NUM = ["hora", "mes", "dia_semana", "fin_semana", "edad_resp", "antig_veh", "alcohol", "alcohol_pos"]
CAT = ["Naturaleza_Accidente", "Causa_Accidente", "Departamento", "Municipio", "Tipo_Superficie", "Caracteristica_Via",
       "Tipo_Calzada", "Tipo_Tramo", "Tipo_Interseccion", "Tipo_Circulacion", "Tipo_Visibilidad", "Tipo_Luminosidad",
       "Prioridad_Paso", "Marca_Vial", "Factor_Atmosferico", "Tipo_de_Maniobra", "Clase_Vehiculo_Responsable",
       "Genero_Responsable", "Responsable_Porta_Licencia"]
d = preparar(d)
if RAPIDO: d = d.iloc[::4].reset_index(drop=True)
corte = int(len(d) * 0.8)
tr, te = d.iloc[:corte], d.iloc[corte:]
INFO["n_vars"] = len(NUM) + len(CAT)
INFO["clases"] = {c: int((d.y == i).sum()) for i, c in enumerate(CLASES)}
INFO["split"] = {"n_train": len(tr), "n_test": len(te), "fecha_corte": str(te.Fecha_Accidente.min().date()),
                 "train_clases": {c: int((tr.y == i).sum()) for i, c in enumerate(CLASES)},
                 "test_clases": {c: int((te.y == i).sum()) for i, c in enumerate(CLASES)},
                 "train_mat_pct": float(100 * (tr.y == 0).mean()), "test_mat_pct": float(100 * (te.y == 0).mean()),
                 "train_les_pct": float(100 * (tr.y == 1).mean()), "test_les_pct": float(100 * (te.y == 1).mean()),
                 "train_fall_pct": float(100 * (tr.y == 2).mean()), "test_fall_pct": float(100 * (te.y == 2).mean())}
print(INFO["split"])
""")
code("""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), CAT),
    ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUM)])
Xtr, Xte = pre.fit_transform(tr[CAT + NUM]), pre.transform(te[CAT + NUM])
ytr, yte = tr.y.values, te.y.values
cin = int(len(tr) * 0.8)                      # validación interna temporal: último 20 % del entrenamiento
Xin, Xva, yin, yva = Xtr[:cin], Xtr[cin:], ytr[:cin], ytr[cin:]
print(Xtr.shape, Xte.shape, Xin.shape, Xva.shape)
INFO["n_features_codificadas"] = int(Xtr.shape[1])
INFO["val_fallecidos"] = int((yva == 2).sum()); INFO["test_fallecidos"] = int((yte == 2).sum())
""")

md("""### 3.2 Modelos de partida y estrategias frente al desbalance (cinco semillas)
Seis algoritmos × tres estrategias con los hiperparámetros por defecto de la Entrega 2. Cada combinación se entrena con cinco semillas y se informa la media y la desviación típica. El perceptrón multicapa de scikit-learn no admite pesos de muestra.""")
code("""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (precision_recall_fscore_support, f1_score, balanced_accuracy_score, confusion_matrix,
                             average_precision_score, fbeta_score)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

MODELOS = {
    "Regresión logística": lambda s, **k: LogisticRegression(max_iter=500, **{"C": 1.0, **k}),
    "Bosque aleatorio": lambda s, **k: RandomForestClassifier(**{"n_estimators": 300, "min_samples_leaf": 3, **k}, n_jobs=NJ, random_state=s),
    "XGBoost": lambda s, **k: XGBClassifier(**{"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8, **k},
                                           tree_method="hist", n_jobs=NJ, random_state=s, verbosity=0),
    "LightGBM": lambda s, **k: LGBMClassifier(**{"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 63, "subsample": 0.8, "colsample_bytree": 0.8, **k},
                                             subsample_freq=1, n_jobs=NJ, random_state=s, verbose=-1),
    "CatBoost": lambda s, **k: CatBoostClassifier(**{"iterations": 300, "depth": 6, "learning_rate": 0.1, **k}, thread_count=NJ, random_seed=s,
                                                  verbose=0, allow_writing_files=False),
    "Perceptrón multicapa": lambda s, **k: MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=100, random_state=s),
}
ESTR = ["Sin tratamiento", "Pesos de clase", "SMOTE"]
def ajustar(m, X, y, estr, s):
    if estr == "SMOTE":
        Xs, ys = SMOTE(random_state=s).fit_resample(X, y); return m.fit(Xs, ys)
    if estr == "Pesos de clase":
        return m.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return m.fit(X, y)
def decidir(P, t=None):
    # t=None: argmax; t: se predice «fallecido» si P(fallecido) >= t y, si no, la mayor de las otras dos clases
    return P.argmax(1) if t is None else np.where(P[:, 2] >= t, 2, P[:, :2].argmax(1))
def metricas(y, p, P=None):
    pr_, rc_, f1_, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    r = {"F1 macro": f1_score(y, p, average="macro"), "Exactitud balanceada": balanced_accuracy_score(y, p),
         "Exhaustividad fallecido": rc_[2], "Precisión fallecido": pr_[2], "F1 fallecido": f1_[2],
         "F2 fallecido": fbeta_score(y == 2, p == 2, beta=2, zero_division=0), "F1 materiales": f1_[0], "F1 lesionados": f1_[1]}
    if P is not None: r["AP fallecido"] = average_precision_score(y == 2, P[:, 2])
    return r
""")
code("""
filas, PRED, PROBA = [], {}, {}
for nombre, mk in MODELOS.items():
    for estr in ESTR:
        if nombre == "Perceptrón multicapa" and estr == "Pesos de clase": continue
        for s in SEEDS:
            t0 = time.time(); m = ajustar(mk(s), Xtr, ytr, estr, s)
            P = m.predict_proba(Xte); p = decidir(P)
            filas.append({"Modelo": nombre, "Estrategia": estr, "semilla": s, **metricas(yte, p, P), "Segundos": time.time() - t0})
            if s == SEED: PRED[(nombre, estr)], PROBA[(nombre, estr)] = p, P
        f = pd.DataFrame(filas); f = f[(f.Modelo == nombre) & (f.Estrategia == estr)]
        print(f"{nombre:22s} {estr:16s} F1m={f['F1 macro'].mean():.3f}±{f['F1 macro'].std(ddof=0):.3f} rec.fall={f['Exhaustividad fallecido'].mean():.3f} ({f.Segundos.sum():.0f}s)")
crudo = pd.DataFrame(filas); crudo.to_csv(RES / "clasificacion_semillas.csv", index=False)
cols = [c for c in crudo.columns if c not in ("Modelo", "Estrategia", "semilla")]
res = crudo.groupby(["Modelo", "Estrategia"], sort=False)[cols].agg(["mean", "std"]).round(4)
res.columns = [f"{a}" if b == "mean" else f"{a} (sd)" for a, b in res.columns]
res = res.reset_index(); res.to_csv(RES / "clasificacion.csv", index=False)
""")
md("### 3.3 Resultados con hiperparámetros por defecto")
code("""
display(res.sort_values("F1 macro", ascending=False).head(10)[["Modelo", "Estrategia", "F1 macro", "F1 macro (sd)", "Exhaustividad fallecido", "Precisión fallecido", "AP fallecido"]])
fig, ax = plt.subplots(figsize=(7, 3.4))
pv = res.pivot(index="Modelo", columns="Estrategia", values="F1 macro")[ESTR]
sd = res.pivot(index="Modelo", columns="Estrategia", values="F1 macro (sd)")[ESTR]
o = res.groupby("Modelo")["F1 macro"].max().sort_values().index
pv.loc[o].plot.barh(ax=ax, width=0.8, xerr=sd.loc[o].values.T, error_kw={"lw": .8})
ax.set_xlabel("F1 macro (prueba; media y desviación de 5 semillas)"); ax.set_ylabel(""); ax.legend(title="", fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "f1_macro.png"); plt.close(fig)
INFO["defecto"] = {"mejor_f1": res.sort_values("F1 macro", ascending=False).iloc[0][["Modelo", "Estrategia", "F1 macro", "F1 macro (sd)", "Exhaustividad fallecido"]].to_dict()}
print(INFO["defecto"])
""")

md("""### 3.4 Ajuste de hiperparámetros con validación cruzada temporal
Búsqueda aleatoria con `TimeSeriesSplit` de 3 pliegues sobre el entrenamiento, con pesos de clase y el F1 macro como criterio. Se ajustan los cinco algoritmos que admiten pesos de muestra. El conjunto de prueba no interviene.""")
code("""
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
ESPACIOS = {
    "Regresión logística": ({"C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}, 5),
    "Bosque aleatorio": ({"n_estimators": [300], "min_samples_leaf": [1, 3, 5, 10, 20], "max_features": ["sqrt", 0.2, 0.4], "max_depth": [None, 15, 30]}, 6),
    "XGBoost": ({"n_estimators": [200, 400, 600], "max_depth": [3, 4, 6, 8], "learning_rate": [0.03, 0.05, 0.1], "min_child_weight": [1, 5, 10],
                 "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.5, 0.8, 1.0], "reg_lambda": [0, 1, 10]}, 14),
    "LightGBM": ({"n_estimators": [200, 400, 600], "num_leaves": [15, 31, 63, 127], "learning_rate": [0.02, 0.05, 0.1], "min_child_samples": [10, 20, 50, 100],
                  "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.5, 0.8, 1.0], "reg_lambda": [0, 1, 10]}, 14),
    "CatBoost": ({"iterations": [200, 400], "depth": [4, 6, 8], "learning_rate": [0.03, 0.1], "l2_leaf_reg": [1, 3, 10]}, 6),
}
if RAPIDO: ESPACIOS = {k: (v[0], 2) for k, v in ESPACIOS.items()}
MEJOR = {}; filas_cv = []
w_tr = compute_sample_weight("balanced", ytr)
for nombre, (esp, n_iter) in ESPACIOS.items():
    t0 = time.time()
    n_iter = min(n_iter, int(np.prod([len(v) for v in esp.values()])))
    bs = RandomizedSearchCV(MODELOS[nombre](SEED), esp, n_iter=n_iter, scoring="f1_macro", cv=TimeSeriesSplit(3), random_state=SEED, n_jobs=1, refit=False)
    bs.fit(Xtr, ytr, sample_weight=w_tr)
    r = pd.DataFrame(bs.cv_results_).sort_values("rank_test_score")
    MEJOR[nombre] = {k: (v.item() if hasattr(v, "item") else v) for k, v in bs.best_params_.items()}
    filas_cv.append({"Modelo": nombre, "Configuraciones": n_iter, "F1 macro (VC temporal)": r.mean_test_score.iloc[0], "Mejores hiperparámetros": json.dumps(MEJOR[nombre]), "Segundos": time.time() - t0})
    print(nombre, round(r.mean_test_score.iloc[0], 4), MEJOR[nombre], f"{time.time() - t0:.0f}s")
cv = pd.DataFrame(filas_cv); cv.to_csv(RES / "hiperparametros.csv", index=False)
INFO["hiperparametros"] = MEJOR
INFO["vc"] = {r.Modelo: {"n": int(r.Configuraciones), "f1": float(r["F1 macro (VC temporal)"])} for _, r in cv.iterrows()}
""")
code("""
# Modelos afinados (pesos de clase) evaluados en prueba con cinco semillas
filas = []
for nombre in MEJOR:
    for s in SEEDS:
        m = ajustar(MODELOS[nombre](s, **MEJOR[nombre]), Xtr, ytr, "Pesos de clase", s)
        P = m.predict_proba(Xte); p = decidir(P)
        filas.append({"Modelo": nombre, "Estrategia": "Pesos de clase (afinado)", "semilla": s, **metricas(yte, p, P)})
        if s == SEED: PRED[(nombre, "afinado")], PROBA[(nombre, "afinado")] = p, P
aj_crudo = pd.DataFrame(filas); aj_crudo.to_csv(RES / "afinado_semillas.csv", index=False)
cols = [c for c in aj_crudo.columns if c not in ("Modelo", "Estrategia", "semilla")]
aj = aj_crudo.groupby("Modelo", sort=False)[cols].agg(["mean", "std"]).round(4)
aj.columns = [a if b == "mean" else f"{a} (sd)" for a, b in aj.columns]; aj = aj.reset_index()
base = res[res.Estrategia == "Pesos de clase"].set_index("Modelo")["F1 macro"]
aj["F1 macro (defecto)"] = aj.Modelo.map(base)
aj.to_csv(RES / "afinado.csv", index=False); display(aj[["Modelo", "F1 macro (defecto)", "F1 macro", "F1 macro (sd)", "Exhaustividad fallecido", "Precisión fallecido", "AP fallecido"]])
INFO["afinado"] = aj.set_index("Modelo").to_dict("index")
""")

md("""### 3.5 Criterio de decisión y umbral para la clase «fallecido»
El uso previsto es priorizar la atención a siniestros que pueden ser mortales, de modo que no detectar uno cuesta más que una falsa alarma. Por eso el criterio que manda es el **F2 de la clase «fallecido»** (pondera la exhaustividad el doble que la precisión). El F1 macro se mantiene como medida global secundaria. El umbral sobre la probabilidad de «fallecido» se elige en la validación interna (último 20 % del entrenamiento) y no en la prueba. El modelo final es el de mayor F2 en validación.""")
code("""
UMBRALES = np.unique(np.r_[np.arange(0.01, 0.10, 0.01), np.arange(0.10, 0.96, 0.02)])
def mejor_umbral(P, y):
    f2 = [fbeta_score(y == 2, decidir(P, t) == 2, beta=2, zero_division=0) for t in UMBRALES]
    return float(UMBRALES[int(np.argmax(f2))]), float(max(f2))
CAND = {  # nombre: (algoritmo, hiperparámetros, estrategia)
    "Regresión logística, pesos (afinada)": ("Regresión logística", MEJOR["Regresión logística"], "Pesos de clase"),
    "Bosque aleatorio, pesos (afinado)": ("Bosque aleatorio", MEJOR["Bosque aleatorio"], "Pesos de clase"),
    "XGBoost, pesos (afinado)": ("XGBoost", MEJOR["XGBoost"], "Pesos de clase"),
    "LightGBM, pesos (afinado)": ("LightGBM", MEJOR["LightGBM"], "Pesos de clase"),
    "CatBoost, pesos (afinado)": ("CatBoost", MEJOR["CatBoost"], "Pesos de clase"),
    "XGBoost, sin tratamiento": ("XGBoost", {}, "Sin tratamiento"),
    "LightGBM, sin tratamiento": ("LightGBM", {}, "Sin tratamiento"),
}
filas = []; PU = {}
for nom, (alg, hp, estr) in CAND.items():
    for s in SEEDS:
        mi = ajustar(MODELOS[alg](s, **hp), Xin, yin, estr, s)
        t, f2v = mejor_umbral(mi.predict_proba(Xva), yva)
        m = ajustar(MODELOS[alg](s, **hp), Xtr, ytr, estr, s); P = m.predict_proba(Xte)
        pa, pu = decidir(P), decidir(P, t)
        filas.append({"Candidato": nom, "semilla": s, "umbral": t, "F2 validación": f2v,
                      **{k + " (umbral)": v for k, v in metricas(yte, pu, P).items()}, **{k + " (argmax)": v for k, v in metricas(yte, pa).items()}})
        if s == SEED: PU[nom] = (P, t, pu, m)
    print(nom, "t=%.2f" % np.median([r["umbral"] for r in filas if r["Candidato"] == nom]))
u_crudo = pd.DataFrame(filas); u_crudo.to_csv(RES / "umbral_semillas.csv", index=False)
cols = [c for c in u_crudo.columns if c not in ("Candidato", "semilla")]
um = u_crudo.groupby("Candidato", sort=False)[cols].agg(["mean", "std"]).round(4)
um.columns = [a if b == "mean" else f"{a} (sd)" for a, b in um.columns]; um = um.reset_index(); um.to_csv(RES / "umbral.csv", index=False)
FINAL = um.sort_values("F2 validación", ascending=False).iloc[0].Candidato
display(um.sort_values("F2 validación", ascending=False)[["Candidato", "umbral", "F2 validación", "Exhaustividad fallecido (umbral)", "Precisión fallecido (umbral)", "F2 fallecido (umbral)", "F1 macro (umbral)", "F2 fallecido (argmax)", "F1 macro (argmax)"]])
print("Modelo final (mayor F2 en validación):", FINAL)
INFO["umbral"] = um.set_index("Candidato").to_dict("index"); INFO["final"] = FINAL
""")
code("""
# Curva precisión-exhaustividad de «fallecido» y efecto del umbral en el modelo final (prueba)
from sklearn.metrics import precision_recall_curve
Pf, tf, pf, mf = PU[FINAL]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3))
for nom, col in [(FINAL, "#c0392b"), ("LightGBM, sin tratamiento", "#0098CD"), ("Regresión logística, pesos (afinada)", "#777777")]:
    pp, rr, _ = precision_recall_curve(yte == 2, PU[nom][0][:, 2]); axs[0].plot(rr, pp, color=col, label=nom, lw=1.2)
    axs[0].scatter([metricas(yte, PU[nom][2])["Exhaustividad fallecido"]], [metricas(yte, PU[nom][2])["Precisión fallecido"]], color=col, s=18, zorder=3)
axs[0].axhline((yte == 2).mean(), color="gray", ls=":", lw=.8); axs[0].set_xlabel("Exhaustividad"); axs[0].set_ylabel("Precisión")
axs[0].legend(frameon=False, fontsize=6, loc="upper right")
ts = np.arange(0.02, 0.9, 0.02); mt = [metricas(yte, decidir(Pf, t)) for t in ts]
axs[1].plot(ts, [x["Exhaustividad fallecido"] for x in mt], label="Exhaustividad", color="#c0392b"); axs[1].plot(ts, [x["Precisión fallecido"] for x in mt], label="Precisión", color="#104862")
axs[1].plot(ts, [x["F2 fallecido"] for x in mt], label="F2", color="#0098CD"); axs[1].axvline(tf, color="gray", ls="--", lw=.8)
axs[1].set_xlabel("Umbral sobre P(fallecido)"); axs[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "umbral_fallecido.png"); plt.close(fig)
cm = confusion_matrix(yte, pf, labels=[0, 1, 2]); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(4.2, 3.6)); ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]}\\n({cmn[i, j]:.0%})", ha="center", va="center", color="white" if cmn[i, j] > .5 else "black", fontsize=8)
ax.set_xticks(range(3), CLASES); ax.set_yticks(range(3), CLASES); ax.set_xlabel("Predicha"); ax.set_ylabel("Real")
fig.tight_layout(); fig.savefig(FIG / "matriz_confusion.png"); plt.close(fig)
INFO["cm_final"] = cm.tolist(); INFO["umbral_final_semilla42"] = tf
INFO["metricas_final_semilla42"] = metricas(yte, pf, Pf)
print(cm, tf)
""")

md("""### 3.6 Pruebas estadísticas entre modelos de clasificación
Prueba exacta de McNemar sobre los aciertos de cada par (todas las clases) y sobre la detección de los siniestros mortales (solo los casos reales de «fallecido»), con corrección de Holm. Además, bootstrap pareado (1 000 remuestreos) de la diferencia de F1 macro y de exhaustividad de «fallecido». Todas las comparaciones usan la semilla 42.""")
code("""
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
PT = {"Final (umbral)": PU[FINAL][2], "LightGBM afinado, argmax": PRED[("LightGBM", "afinado")], "CatBoost afinado, argmax": PRED[("CatBoost", "afinado")],
      "XGBoost afinado, argmax": PRED[("XGBoost", "afinado")], "LightGBM, pesos (Entrega 2)": PRED[("LightGBM", "Pesos de clase")],
      "Regresión logística (referencia)": PRED[("Regresión logística", "Sin tratamiento")]}
PARES = [("Final (umbral)", b) for b in list(PT)[1:]] + [("LightGBM afinado, argmax", "CatBoost afinado, argmax"), ("LightGBM afinado, argmax", "XGBoost afinado, argmax"),
         ("LightGBM afinado, argmax", "LightGBM, pesos (Entrega 2)"), ("CatBoost afinado, argmax", "Regresión logística (referencia)")]
rng = np.random.default_rng(SEED); NB = 200 if RAPIDO else 1000
idx = rng.integers(0, len(yte), size=(NB, len(yte)))
def mc(a, b, mask=None):
    ca, cb = (PT[a] == yte), (PT[b] == yte)
    if mask is not None: ca, cb = (PT[a] == 2)[mask], (PT[b] == 2)[mask]
    t = [[(ca & cb).sum(), (ca & ~cb).sum()], [(~ca & cb).sum(), (~ca & ~cb).sum()]]
    return mcnemar(t, exact=True).pvalue, int((ca & ~cb).sum()), int((~ca & cb).sum())
filas = []
for a, b in PARES:
    p_all, a1, b1 = mc(a, b); p_f, a2, b2 = mc(a, b, yte == 2)
    dif = np.array([f1_score(yte[i], PT[a][i], average="macro") - f1_score(yte[i], PT[b][i], average="macro") for i in idx])
    rec = np.array([((PT[a][i] == 2) & (yte[i] == 2)).sum() / max((yte[i] == 2).sum(), 1) - ((PT[b][i] == 2) & (yte[i] == 2)).sum() / max((yte[i] == 2).sum(), 1) for i in idx])
    filas.append({"A": a, "B": b, "ΔF1 macro": f1_score(yte, PT[a], average="macro") - f1_score(yte, PT[b], average="macro"),
                  "IC95 ΔF1": f"[{np.percentile(dif, 2.5):+.3f}; {np.percentile(dif, 97.5):+.3f}]",
                  "ΔExhaustividad fallecido": ((PT[a] == 2) & (yte == 2)).sum() / (yte == 2).sum() - ((PT[b] == 2) & (yte == 2)).sum() / (yte == 2).sum(),
                  "IC95 ΔExh.": f"[{np.percentile(rec, 2.5):+.3f}; {np.percentile(rec, 97.5):+.3f}]",
                  "p McNemar (todas)": p_all, "p McNemar (fallecidos)": p_f, "mortales: solo A / solo B": f"{a2} / {b2}"})
pt = pd.DataFrame(filas)
pt["p Holm (todas)"] = multipletests(pt["p McNemar (todas)"], method="holm")[1]
pt["p Holm (fallecidos)"] = multipletests(pt["p McNemar (fallecidos)"], method="holm")[1]
pt.round(4).to_csv(RES / "pruebas_clasificacion.csv", index=False); display(pt.round(4))
INFO["pruebas_clf"] = pt.round(5).to_dict("records")
""")

md("""### 3.7 Contraste de las explicaciones abiertas: por qué SMOTE no ayuda a los árboles
En la Entrega 2 se atribuyó a que el sobremuestreo sintético interpola sobre variables binarias (*one-hot*) y no aporta información nueva. Se contrastan tres hechos: (1) si las tres estrategias ordenan igual los siniestros (AP de «fallecido», que no depende del umbral); (2) si el modelo sin tratamiento con el umbral elegido alcanza lo que logran los pesos; (3) si un sobremuestreo que respeta las variables categóricas (SMOTE-NC) o la simple réplica (*random oversampling*) cambia el resultado.""")
code("""
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from sklearn.preprocessing import OrdinalEncoder
# (1) AP de «fallecido» por estrategia (media de semillas)
ap = res.pivot(index="Modelo", columns="Estrategia", values="AP fallecido")[ESTR]; display(ap.round(3))
# (3) Variantes con LightGBM sobre variables ordinales con categorías nativas
oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(tr[CAT])
def ordinal(df):
    X = df[CAT + NUM].copy(); X[CAT] = oe.transform(df[CAT]).astype(int); return X
Otr, Ote = ordinal(tr), ordinal(te)
med_num = Otr[NUM].median()
Otr[NUM] = Otr[NUM].fillna(med_num); Ote[NUM] = Ote[NUM].fillna(med_num)
sc_num = StandardScaler().fit(Otr[NUM])
Otr[NUM] = sc_num.transform(Otr[NUM]); Ote[NUM] = sc_num.transform(Ote[NUM])
catidx = list(range(len(CAT)))
filas = []
for s in SEEDS:
    for nom, mk in [("Sin tratamiento", None), ("Pesos de clase", "w"), ("Réplica (sobremuestreo aleatorio)", RandomOverSampler(random_state=s)),
                    ("SMOTE-NC", SMOTENC(categorical_features=catidx, random_state=s))]:
        Xa, ya = Otr, ytr
        if mk is not None and mk != "w": Xa, ya = mk.fit_resample(Otr, ytr)
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=NJ, random_state=s, verbose=-1)
        m.fit(Xa, ya, categorical_feature=catidx, **({"sample_weight": compute_sample_weight("balanced", ytr)} if mk == "w" else {}))
        P = m.predict_proba(Ote); filas.append({"Variante": nom, "semilla": s, **metricas(yte, decidir(P), P)})
sm = pd.DataFrame(filas).groupby("Variante", sort=False)[["F1 macro", "Exhaustividad fallecido", "Precisión fallecido", "AP fallecido"]].agg(["mean", "std"]).round(4)
sm.columns = [a if b == "mean" else f"{a} (sd)" for a, b in sm.columns]; sm = sm.reset_index(); sm.to_csv(RES / "smote_variantes.csv", index=False); display(sm)
INFO["smote"] = {"ap": ap.round(4).to_dict("index"), "variantes": sm.set_index("Variante").to_dict("index")}
# (2) sin tratamiento + umbral frente a pesos con argmax (datos de 3.5)
lg = um.set_index("Candidato")
INFO["smote"]["lgbm_sin_trat_umbral"] = {k: float(lg.loc["LightGBM, sin tratamiento", k]) for k in ["F1 macro (umbral)", "F2 fallecido (umbral)", "Exhaustividad fallecido (umbral)", "F2 fallecido (argmax)"]}
print(INFO["smote"]["lgbm_sin_trat_umbral"])
""")

md("""### 3.8 Sensibilidad al periodo de estudio
Mismo protocolo (LightGBM con pesos de clase, hiperparámetros por defecto, partición 80/20) con toda la extracción hasta diciembre de 2026, para cuantificar el efecto de usar datos de 2026, que no están consolidados.""")
code("""
dfull = preparar(sin_all[sin_all["Tipo_Daño"] != "SOBREAVERIGUAR"].assign(y=lambda x: x["Tipo_Daño"].map({"MATERIALES LEVES": 0, "MATERIALES CONSIDERABLES": 0, "PERSONALES": 1, "FALLECIDO": 2})))
if RAPIDO: dfull = dfull.iloc[::4].reset_index(drop=True)
cf = int(len(dfull) * 0.8); trf, tef = dfull.iloc[:cf], dfull.iloc[cf:]
pref = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), CAT),
                          ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUM)])
Xf, Xtf = pref.fit_transform(trf[CAT + NUM]), pref.transform(tef[CAT + NUM])
filas = []
for s in SEEDS:
    m = ajustar(MODELOS["LightGBM"](s), Xf, trf.y.values, "Pesos de clase", s); filas.append(metricas(tef.y.values, decidir(m.predict_proba(Xtf)), m.predict_proba(Xtf)))
sf = pd.DataFrame(filas).mean()
INFO["sens"] = {"n": len(dfull), "fecha_corte": str(tef.Fecha_Accidente.min().date()), "train_mat_pct": float(100 * (trf.y == 0).mean()), "test_mat_pct": float(100 * (tef.y == 0).mean()),
                "train_les_pct": float(100 * (trf.y == 1).mean()), "test_les_pct": float(100 * (tef.y == 1).mean()),
                "f1_macro": float(sf["F1 macro"]), "rec_fall": float(sf["Exhaustividad fallecido"]), "prec_fall": float(sf["Precisión fallecido"]), "f1_materiales": float(sf["F1 materiales"]),
                "f1_macro_consol": float(res[(res.Modelo == "LightGBM") & (res.Estrategia == "Pesos de clase")]["F1 macro"].iloc[0]),
                "f1_materiales_consol": float(res[(res.Modelo == "LightGBM") & (res.Estrategia == "Pesos de clase")]["F1 materiales"].iloc[0])}
print(INFO["sens"])
""")

md("### 3.9 Variables más influyentes (SHAP) del modelo final")
code("""
import shap
nombres = pre.get_feature_names_out()
muestra = np.random.default_rng(SEED).choice(Xte.shape[0], min(1500, Xte.shape[0]), replace=False)
# Se mantiene Xs en formato disperso (igual que en el entrenamiento) para no alterar el manejo de ceros implícitos en XGBoost.
Xs = Xte[muestra]
alg_final = CAND[FINAL][0]
mod_shap = mf if alg_final in ("XGBoost", "LightGBM", "Bosque aleatorio", "CatBoost") else PU["LightGBM, pesos (afinado)"][3]
sv = shap.TreeExplainer(mod_shap).shap_values(Xs)
sv = np.stack(sv, -1) if isinstance(sv, list) else sv
imp = np.abs(sv[:, :, 2]).mean(0)
top = pd.Series(imp, index=[n.split("__", 1)[1] for n in nombres]).sort_values(ascending=False)
display(top.head(12).round(4))
INFO["shap"] = {"modelo": FINAL, "top": {k: float(v) for k, v in top.head(10).items()}}
fig, ax = plt.subplots(figsize=(6.4, 3.6))
top.head(12)[::-1].plot.barh(ax=ax, color="#104862"); ax.set_xlabel("Media del |valor SHAP|, clase «fallecido»")
fig.tight_layout(); fig.savefig(FIG / "shap_fallecido.png"); plt.close(fig)
""")

md("## 4. Pronóstico mensual de personas fallecidas")
code("""
def mensual(col):
    f = fall[fall[col].dt.year.between(2008, 2025)]
    s = f.groupby(f[col].dt.to_period("M")).size()
    return s.reindex(pd.period_range("2008-01", "2025-12", freq="M"), fill_value=0).astype(float)
serie, serie_acc = mensual("FechaMuerte"), mensual("FechaAccidente")
INFO["serie_acc"] = {"total": int(serie_acc.sum()), "meses_distintos": int((serie != serie_acc).sum()), "dif_abs_max": int((serie - serie_acc).abs().max())}
serie.index = serie.index.to_timestamp()
INFO["serie"] = {"meses": len(serie), "total": int(serie.sum()), "media": float(serie.mean()), "min": int(serie.min()),
                 "max": int(serie.max()), "min_fecha": str(serie.idxmin().date()), "max_fecha": str(serie.idxmax().date()), "mes_2020_04": int(serie["2020-04-01"])}
print(INFO["serie"])
fig, ax = plt.subplots(figsize=(7.2, 2.8))
ax.plot(serie.index, serie.values, color="#104862", lw=1)
ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-12-31"), color="#0098CD", alpha=.15, label="Restricciones de 2020")
ax.set_ylabel("Fallecidos por mes"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "serie_mensual.png"); plt.close(fig)
""")
md("""### 4.1 Modelos y validación con origen móvil
Primer origen tras 120 meses (diciembre de 2017), horizonte de 12 meses. Para las pruebas estadísticas se usa un origen cada mes (85 orígenes). Las métricas de la tabla principal usan un origen cada 6 meses (15 orígenes), igual que en la Entrega 2. MASE escalado con el error del ingenuo estacional en el entrenamiento. Se añade una red LSTM (promedio de 3 inicializaciones).""")
code("""
import logging; logging.getLogger("cmdstanpy").setLevel(logging.ERROR); logging.getLogger("prophet").setLevel(logging.ERROR)
import torch, torch.nn as nn
torch.set_num_threads(4)
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet

H, INI = 12, 120
PASO_ALL, PASO_PRINCIPAL = (12 if RAPIDO else 1), 6
def f_naive(y):  return np.array([y.iloc[-12 + (h % 12)] for h in range(H)])
def f_ets(y):    return ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12).fit().forecast(H).values
def f_sarima(y): return SARIMAX(y, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False).forecast(H).values
def f_prophet(y):
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(pd.DataFrame({"ds": y.index, "y": y.values}))
    return m.predict(pd.DataFrame({"ds": pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=H, freq="MS")})).yhat.values
def f_lgbm(y):
    X = pd.DataFrame({f"l{k}": y.shift(k) for k in range(1, 13)}); X["mes"] = y.index.month; ok = X.dropna().index
    from lightgbm import LGBMRegressor
    m = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=8, min_child_samples=5, random_state=SEED, verbose=-1, n_jobs=4).fit(X.loc[ok], y.loc[ok])
    hist, fechas, out = list(y.values), pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=H, freq="MS"), []
    for f in fechas:
        x = pd.DataFrame([[hist[-k] for k in range(1, 13)] + [f.month]], columns=X.columns)
        out.append(float(m.predict(x)[0])); hist.append(out[-1])
    return np.array(out)
class LSTM(nn.Module):
    def __init__(s, h=32):
        super().__init__(); s.rnn = nn.LSTM(3, h, batch_first=True); s.out = nn.Sequential(nn.Linear(h + 2, 32), nn.ReLU(), nn.Linear(32, H))
    def forward(s, x, mes0):
        _, (hn, _) = s.rnn(x); return s.out(torch.cat([hn[-1], mes0], 1))
def _ciclo(meses): a = 2 * np.pi * (np.asarray(meses) - 1) / 12; return np.stack([np.sin(a), np.cos(a)], -1)
def f_lstm(y, semillas=(0, 1, 2), epocas=250):
    mu, sd = y.mean(), y.std(); z = ((y - mu) / sd).values; mes = y.index.month.values
    X, M0, Y = [], [], []
    for t in range(12, len(z) - H + 1):
        X.append(np.c_[z[t - 12:t], _ciclo(mes[t - 12:t])]); M0.append(_ciclo(mes[t])); Y.append(z[t:t + H])
    X, M0, Y = (torch.tensor(np.array(a), dtype=torch.float32) for a in (X, M0, Y))
    xl = torch.tensor(np.c_[z[-12:], _ciclo(mes[-12:])], dtype=torch.float32)[None]
    prox = (y.index[-1] + pd.offsets.MonthBegin(1)).month; m0 = torch.tensor(_ciclo(prox), dtype=torch.float32)[None]
    out = []
    for s in semillas:
        torch.manual_seed(s); net = LSTM(); opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-3)
        for _ in range(epocas):
            opt.zero_grad(); loss = nn.functional.mse_loss(net(X, M0), Y); loss.backward(); opt.step()
        with torch.no_grad(): out.append(net(xl, m0).numpy()[0])
    return np.mean(out, 0) * sd + mu
PRON = {"Ingenuo estacional": f_naive, "Suavizado exponencial": f_ets, "SARIMA": f_sarima, "Prophet": f_prophet, "LightGBM con retardos": f_lgbm, "LSTM": f_lstm}
reg = []
t0 = time.time()
for o in range(INI, len(serie) - H + 1, PASO_ALL):
    y, real = serie.iloc[:o], serie.iloc[o:o + H].values
    esc = np.mean(np.abs(y.values[12:] - y.values[:-12]))
    for nom, f in PRON.items():
        p = f(y)
        for h in range(H):
            reg.append({"origen": str(y.index[-1].date()), "o": o, "modelo": nom, "h": h + 1, "objetivo": str(serie.index[o + h].date()), "real": real[h], "pred": p[h], "esc": esc})
reg = pd.DataFrame(reg); reg["err"] = (reg.real - reg.pred).abs()
reg.to_csv(RES / "pronostico_detalle.csv", index=False)
print(reg.origen.nunique(), "orígenes;", len(reg), "predicciones;", round(time.time() - t0), "s")
""")
code("""
ORDEN = ["Ingenuo estacional", "Suavizado exponencial", "SARIMA", "Prophet", "LightGBM con retardos", "LSTM"]
def tabla(r):
    t = r.groupby("modelo").apply(lambda g: pd.Series({"MAE": g.err.mean(), "RMSE": np.sqrt(((g.real - g.pred) ** 2).mean()), "MASE": (g.err / g.esc).mean()}))
    return t.loc[ORDEN].round(3)
r6 = reg[((reg.o - INI) % PASO_PRINCIPAL) == 0] if not RAPIDO else reg
met, met_all = tabla(r6), tabla(reg)
display(met); display(met_all)
met.to_csv(RES / "pronostico_metricas.csv"); met_all.to_csv(RES / "pronostico_metricas_85.csv")
mh = r6.assign(mase=r6.err / r6.esc).pivot_table(index="h", columns="modelo", values="mase")[ORDEN]
mh.round(3).to_csv(RES / "pronostico_mase_horizonte.csv")
fig, ax = plt.subplots(figsize=(6.6, 3.2))
for c in mh.columns: ax.plot(mh.index, mh[c], marker="o", ms=3, label=c)
ax.axhline(1, color="gray", ls="--", lw=.8); ax.set_xlabel("Horizonte (meses)"); ax.set_ylabel("MASE"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "mase_horizonte.png"); plt.close(fig)
INFO["pron"] = {"n_origenes": int(r6.origen.nunique()), "n_origenes_todos": int(reg.origen.nunique()), "mejor": met["MASE"].idxmin(), "metricas": met.to_dict("index"),
                "metricas_todos": met_all.to_dict("index"), "mase_h": {k: [float(v) for v in mh[k]] for k in mh.columns}}
""")
md("""### 4.2 Pruebas estadísticas entre modelos de pronóstico (Diebold-Mariano)
Prueba de Diebold-Mariano bilateral con pérdida de error absoluto y la corrección de Harvey-Leybourne-Newbold, sobre el diferencial de pérdida medio por origen (85 orígenes mensuales, varianza de largo plazo de Newey-West con 11 retardos porque los horizontes se solapan). Se acompaña de una prueba de rangos con signo de Wilcoxon.""")
code("""
from scipy import stats
def dm(l1, l2, h=H):
    d = np.asarray(l1) - np.asarray(l2); n = len(d); dc = d - d.mean()
    g = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(h)]
    var = (g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))) / n
    var = max(var, 1e-12); st = d.mean() / np.sqrt(var)
    st *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)              # corrección HLN
    return st, 2 * (1 - stats.t.cdf(abs(st), n - 1)), d.mean()
loss = reg.groupby(["origen", "modelo"]).err.mean().unstack()[ORDEN]
filas = []
PARES_P = [("Prophet", "SARIMA"), ("Prophet", "Suavizado exponencial"), ("SARIMA", "Suavizado exponencial"), ("Prophet", "Ingenuo estacional"),
           ("SARIMA", "Ingenuo estacional"), ("Suavizado exponencial", "Ingenuo estacional"), ("LSTM", "Prophet"), ("LSTM", "Ingenuo estacional"), ("LightGBM con retardos", "Prophet")]
for a, b in PARES_P:
    st, p, md_ = dm(loss[a], loss[b]); w = stats.wilcoxon(loss[a], loss[b]).pvalue if len(loss) > 5 else np.nan
    filas.append({"Modelo A": a, "Modelo B": b, "Diferencia media de MAE (A-B)": md_, "Estadístico DM": st, "p DM": p, "p Wilcoxon": w})
dmt = pd.DataFrame(filas); dmt["p Holm"] = multipletests(dmt["p DM"], method="holm")[1]
dmt.round(4).to_csv(RES / "pruebas_pronostico.csv", index=False); display(dmt.round(4))
INFO["dm"] = dmt.round(5).to_dict("records")
""")
md("""### 4.3 Contraste de la explicación de los picos en los horizontes 5 y 11
En la Entrega 2 los picos del MASE en los horizontes 5 y 11 se atribuyeron a hipótesis. Con orígenes en diciembre y junio, los horizontes 5 y 11 caen en mayo y noviembre. Se comprueba si el error se concentra en esos meses del calendario (todos los orígenes) y en qué años.""")
code("""
reg["mase"] = reg.err / reg.esc
reg["mes_obj"] = pd.to_datetime(reg.objetivo).dt.month; reg["anio_obj"] = pd.to_datetime(reg.objetivo).dt.year
pm = reg[reg.modelo.isin(["SARIMA", "Prophet", "Suavizado exponencial"])]
por_mes = pm.pivot_table(index="mes_obj", columns="modelo", values="mase"); por_mes.round(3).to_csv(RES / "mase_mes_objetivo.csv"); display(por_mes.round(2))
por_anio = pm[pm.mes_obj.isin([5, 11])].pivot_table(index="anio_obj", columns="mes_obj", values="mase", aggfunc="mean"); display(por_anio.round(2))
real_mes = serie.groupby(serie.index.month).agg(["mean", "std"]).round(1); display(real_mes.T)
r6x = r6[r6.modelo.isin(["SARIMA", "Prophet", "Suavizado exponencial"])].assign(mase=lambda x: x.err / x.esc)
r6x["origen_mes"] = pd.to_datetime(r6x.origen).dt.month
cruce = r6x[r6x.h.isin([5, 11])].pivot_table(index=["origen_mes", "h"], values="mase", aggfunc="mean"); display(cruce.round(2))
INFO["picos"] = {"mase_mes": por_mes.mean(axis=1).round(3).to_dict(), "mase_mes_modelo": por_mes.round(3).to_dict("index"),
                 "mes_max": int(por_mes.mean(axis=1).idxmax()), "por_anio_5_11": por_anio.round(2).to_dict("index"),
                 "std_mes": real_mes["std"].to_dict(), "media_mes": real_mes["mean"].to_dict(), "cruce": {f"{a}-{b}": float(v) for (a, b), v in cruce["mase"].items()}}
fig, ax = plt.subplots(figsize=(6.4, 2.8))
for c in por_mes.columns: ax.plot(por_mes.index, por_mes[c], marker="o", ms=3, label=c)
ax.set_xticks(range(1, 13)); ax.set_xlabel("Mes del año del mes pronosticado"); ax.set_ylabel("MASE"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "mase_mes_objetivo.png"); plt.close(fig)
""")
md("## 5. Guardado de cifras para la memoria")
code("""
json.dump(INFO, open(RES / "info.json", "w"), ensure_ascii=False, indent=1, default=str)
print(len(json.dumps(INFO, default=str)), "bytes")
""")
nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "experimentos.ipynb")
print("ok", len(C), "celdas")
