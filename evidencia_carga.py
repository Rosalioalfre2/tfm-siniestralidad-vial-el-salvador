"""Evidencia sobre la carga de los registros (fecha de creación en la base): escribe resultados/carga.json."""
import json
import pandas as pd
s = pd.read_csv("datos/siniestros.csv", parse_dates=["Fecha_Accidente", "created_at"], low_memory=False)
s = s[s["Tipo_Daño"].str.upper() != "SOBREAVERIGUAR"]
s["mat"] = s["Tipo_Daño"].str.upper().str.contains("MATERIALES")
lote = s.created_at.dt.date == pd.Timestamp("2026-02-13").date()
post = s[~lote]
out = {
    "fecha_lote": "2026-02-13", "n_lote": int(lote.sum()), "pct_lote": float(100 * lote.mean()),
    "lote_fecha_acc_max": str(s[lote].Fecha_Accidente.max().date()), "lote_mat_pct": float(100 * s[lote].mat.mean()),
    "n_post": int(len(post)), "post_fecha_acc_min": str(post.Fecha_Accidente.min().date()), "post_mat_pct": float(100 * post.mat.mean()),
    "post_desde_2026_02_11_mat_pct": float(100 * post[post.Fecha_Accidente >= "2026-02-11"].mat.mean()),
    "post_antes_2026_02_11": int((post.Fecha_Accidente < "2026-02-11").sum()),
    "post_antes_mat_pct": float(100 * post[post.Fecha_Accidente < "2026-02-11"].mat.mean()),
}
json.dump(out, open("resultados/carga.json", "w"), ensure_ascii=False, indent=1)
print(out)
