"""Figuras adicionales a partir de resultados/*.csv (no reentrena nada). Ejecutar tras experimentos.ipynb."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
R, F = Path("resultados"), Path("figuras")
COL = {"Prophet": "#0098CD", "SARIMA": "#104862", "Suavizado exponencial": "#7f8c8d", "LSTM": "#c0392b", "Ingenuo estacional": "#e67e22"}

d = pd.read_csv(R / "pronostico_detalle.csv", parse_dates=["objetivo"])
d["mase"] = d.err / d.esc
# 1. Último origen: real frente a pronóstico
ult = d[d.origen == d.origen.max()]
fig, ax = plt.subplots(figsize=(6.8, 3))
real = ult[ult.modelo == "Prophet"].set_index("objetivo").real
ax.plot(real.index, real.values, color="black", lw=1.6, marker="o", ms=3, label="Real")
for m in ["Prophet", "SARIMA", "Suavizado exponencial", "LSTM"]:
    s = ult[ult.modelo == m].set_index("objetivo").pred; ax.plot(s.index, s.values, color=COL[m], lw=1, marker="o", ms=2, label=m)
ax.set_ylabel("Fallecidos por mes"); ax.legend(frameon=False, fontsize=7, ncol=3)
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
fig.tight_layout(); fig.savefig(F / "pronostico_ultimo_origen.png"); plt.close(fig)
# 2. MASE por año del mes pronosticado
t = d[d.modelo.isin(["Prophet", "SARIMA", "Suavizado exponencial"])].assign(anio=lambda x: x.objetivo.dt.year)
py = t.pivot_table(index="anio", columns="modelo", values="mase"); py.round(3).to_csv(R / "mase_anio_objetivo.csv")
fig, ax = plt.subplots(figsize=(6.4, 2.8))
for m in py.columns: ax.plot(py.index, py[m], marker="o", ms=3, label=m, color=COL[m])
ax.axhline(1, color="gray", ls="--", lw=.8); ax.set_ylabel("MASE"); ax.set_xlabel("Año del mes pronosticado"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(F / "mase_anio_objetivo.png"); plt.close(fig)
# 3. Variabilidad entre semillas del F1 macro
a = pd.read_csv(R / "clasificacion_semillas.csv"); b = pd.read_csv(R / "afinado_semillas.csv")
a = a[a.Estrategia == "Pesos de clase"].assign(Config="Por defecto"); b = b.assign(Config="Afinado")
x = pd.concat([a, b]); mods = ["Regresión logística", "Bosque aleatorio", "XGBoost", "LightGBM", "CatBoost"]
fig, ax = plt.subplots(figsize=(6.6, 3))
for i, m in enumerate(mods):
    for j, (c, col) in enumerate([("Por defecto", "#0098CD"), ("Afinado", "#104862")]):
        v = x[(x.Modelo == m) & (x.Config == c)]["F1 macro"].values
        ax.scatter(np.full(len(v), i + (j - .5) * .3) + np.random.default_rng(0).uniform(-.04, .04, len(v)), v, color=col, s=14, label=c if i == 0 else None)
ax.set_xticks(range(len(mods)), mods, fontsize=7.5); ax.set_ylabel("F1 macro (una marca por semilla)"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(F / "semillas_f1.png"); plt.close(fig)
print("ok")
