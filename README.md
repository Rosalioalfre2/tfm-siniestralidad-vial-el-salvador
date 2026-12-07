# TFM: predicción de la siniestralidad vial en El Salvador

Código del Trabajo Fin de Máster (Máster Universitario en Inteligencia Artificial, UNIR): comparativa de modelos para clasificar la gravedad de los siniestros (2024-2025) y pronosticar la serie mensual de personas fallecidas (2008-2025), con datos de la Policía Nacional Civil consolidados por el ONASEVI.

> Este repositorio es público solo durante el periodo de revisión del trabajo. El ONASEVI no autoriza la publicación permanente del código; después pasará a privado.

## Contenido
- `datos/`: extracción anonimizada (sin nombres, DUI, placas, direcciones ni coordenadas; identificador de inspección convertido en un código irreversible; licencia reducida a SÍ/NO).
- `extraer_datos.py`: extracción y anonimización desde la base del ONASEVI (requiere acceso por VPN y variables `ONASEVI_APPSETTINGS`, `ONASEVI_DB_HOST`, `ONASEVI_DB_PORT`; no se incluyen credenciales).
- `build_notebook.py`: genera `experimentos.ipynb`, que entrena y evalúa todos los modelos y escribe `resultados/` y `figuras/`.
- `evidencia_carga.py`, `figuras_extra.py`: análisis y figuras complementarias.
- `build_entrega3.py`, `regenerar.sh`, `actualizar_indices.py`: generan el documento Word a partir de `resultados/`.

## Reproducir los experimentos
```sh
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 experimentos.ipynb   # unos 25 minutos con 16 núcleos
python evidencia_carga.py && python figuras_extra.py
```
Bibliotecas principales: scikit-learn 1.9, XGBoost 3.4, LightGBM 4.7, CatBoost 1.2, imbalanced-learn 0.14, statsmodels 0.15, Prophet 1.5, PyTorch 2.15 (CPU), SHAP 0.54, pandas 3.1.
