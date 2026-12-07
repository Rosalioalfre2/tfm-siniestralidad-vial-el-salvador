"""Entrega 3 del TFM (borrador final): memoria completa sobre la plantilla oficial.

Reutiliza el contenido de los capítulos 1 a 3 de la Entrega 1 (con las cifras actualizadas) y escribe los capítulos 4 a 7,
el resumen, el abstract y los anexos. Las cifras salen de resultados/info.json y resultados/*.csv, que escribe experimentos.ipynb.
Ejecutar: ~/.cache/tfe-venv/bin/python build_entrega3.py
"""
import copy
import json
import re
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "entrega1"))
import build_entrega1 as b1  # noqa: E402

OUT = HERE / "Entrega3_TFM_Rosalio_Monterrosa.docx"
FECHA_ENTREGA = "7 de diciembre de 2026"
FECHA_EXTRACCION = "5 de diciembre de 2026"
R = HERE / "resultados"

I = json.load(open(R / "info.json"))
CARGA = json.load(open(R / "carga.json"))
CLF = pd.read_csv(R / "clasificacion.csv")
AJ = pd.read_csv(R / "afinado.csv").set_index("Modelo")
UM = pd.read_csv(R / "umbral.csv").set_index("Candidato")
PT = pd.read_csv(R / "pruebas_clasificacion.csv").replace("LightGBM, pesos (Entrega 2)", "LightGBM, pesos (por defecto)")
SMV = pd.read_csv(R / "smote_variantes.csv").set_index("Variante")
HP = pd.read_csv(R / "hiperparametros.csv").set_index("Modelo")
PRON = pd.read_csv(R / "pronostico_metricas.csv", index_col=0)
PRON85 = pd.read_csv(R / "pronostico_metricas_85.csv", index_col=0)
DM = pd.read_csv(R / "pruebas_pronostico.csv")
MASEH = pd.read_csv(R / "pronostico_mase_horizonte.csv", index_col=0)
MESOBJ = pd.read_csv(R / "mase_mes_objetivo.csv", index_col=0)
MENS = pd.read_csv(R / "composicion_mensual.csv", index_col=0)


def n(x):
    return f"{int(round(x)):,}".replace(",", " ")


def d(x, k=3):
    return f"{x:.{k}f}".replace(".", ",")


def pc(x, k=1):
    return f"{100 * x:.{k}f}".replace(".", ",") + " %"


def pm(m, s, k=3):
    return f"{d(m, k)} ± {d(s, k)}"


def nice(var):
    for pre, lab in (("Naturaleza_Accidente_", "naturaleza «"), ("Causa_Accidente_", "causa «"), ("Clase_Vehiculo_Responsable_", "vehículo responsable «"),
                     ("Municipio_", "municipio «"), ("Departamento_", "departamento «"), ("Tipo_Calzada_", "calzada «"), ("Tipo_Luminosidad_", "luminosidad «"),
                     ("Marca_Vial_", "marca vial «"), ("Tipo_Tramo_", "tramo «"), ("Tipo_Superficie_", "superficie «"), ("Caracteristica_Via_", "vía «"),
                     ("Tipo_de_Maniobra_", "maniobra «"), ("Genero_Responsable_", "género «"), ("Responsable_Porta_Licencia_", "licencia «")):
        if var.startswith(pre):
            v = var[len(pre):].lower()
            return lab + (v.title() if pre in ("Municipio_", "Departamento_") else v) + "»"
    return {"hora": "hora del siniestro", "antig_veh": "antigüedad del vehículo", "dia_semana": "día de la semana",
            "edad_resp": "edad del responsable", "mes": "mes del siniestro", "fin_semana": "fin de semana",
            "alcohol": "grados de alcohol", "alcohol_pos": "alcohol positivo"}.get(var, var)


def peq(p):
    return "p < 0,001" if p < 0.001 else f"p = {d(p, 3)}"


# ------------------------------------------------------------------ cifras derivadas
NT = I["n_siniestros"]
T = I["tipo_dano"]
NV = NT - T.get("SOBREAVERIGUAR", 0)
CL = I["clases"]
SP = I["split"]
C = I["consol"]
SE = I["serie"]
FINAL = I["final"]
UF = UM.loc[FINAL]
CMF = I["cm_final"]
rec_cm = [CMF[i][i] / sum(CMF[i]) for i in range(3)]
prec_cm = [CMF[i][i] / sum(CMF[r][i] for r in range(3)) for i in range(3)]
SH = I["shap"]
SMI = I["smote"]
SEN = I["sens"]
PI = I["picos"]
NSEM = len(I["seeds"])
clf = lambda m, e: CLF[(CLF.Modelo == m) & (CLF.Estrategia == e)].iloc[0]
base = clf("Regresión logística", "Sin tratamiento")
mejor_def = CLF.sort_values("F1 macro", ascending=False).iloc[0]
lg_def = clf("LightGBM", "Pesos de clase")
ALG_FINAL = FINAL.split(",")[0]
FINAL_TXT = f"{ALG_FINAL} con pesos de clase afinado"
N_TEST_F = I["test_fallecidos"]

# Si el cuaderno se vuelve a ejecutar y estas conclusiones dejan de ser ciertas, el texto hay que revisarlo.
assert (I["fecha_min"], I["fecha_max"]) == ("2024-01-01", "2025-12-31") and NSEM == 5
assert "afinad" in FINAL and "sin tratamiento" not in FINAL
assert C["mat_pct_2026_11"] < 20 < C["mat_pct_2024_25_min"]
assert CARGA["post_desde_2026_02_11_mat_pct"] < 25 < CARGA["lote_mat_pct"]
assert PRON["MASE"].idxmin() == "Prophet" and PRON.loc["LSTM", "MASE"] > 1 > PRON.loc["Prophet", "MASE"]
dmr = lambda a, b: DM[(DM["Modelo A"] == a) & (DM["Modelo B"] == b)].iloc[0]
assert dmr("Prophet", "SARIMA")["p DM"] > 0.05 and dmr("Prophet", "Suavizado exponencial")["p DM"] > 0.05
assert dmr("LSTM", "Prophet")["p DM"] < 0.05 and dmr("SARIMA", "Ingenuo estacional")["p DM"] < 0.05
assert PI["mes_max"] == 5
assert abs(SMI["ap"]["LightGBM"]["SMOTE"] - SMI["ap"]["LightGBM"]["Sin tratamiento"]) < 0.03
assert SMV.loc["SMOTE-NC", "AP fallecido"] < SMV.loc["Sin tratamiento", "AP fallecido"]
assert UF["Exhaustividad fallecido (umbral)"] > 5 * base["Exhaustividad fallecido"]

mes_nombre = {1: "enero", 2: "febrero", 3: "marzo", 4: "abril", 5: "mayo", 6: "junio", 7: "julio", 8: "agosto", 9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre"}
mase_mes = MESOBJ.mean(axis=1)
mase_mayo, mase_resto = mase_mes.loc[5], mase_mes.drop(5).mean()
anios_mayo = sorted(((v["5"] if "5" in v else v[5], int(k)) for k, v in PI["por_anio_5_11"].items()), reverse=True)[:2]
DET = pd.read_csv(R / "pronostico_detalle.csv", parse_dates=["objetivo"])
DET["mase"] = DET.err / DET.esc
DET3 = DET[DET.modelo.isin(["Prophet", "SARIMA", "Suavizado exponencial"])].assign(mes=lambda x: x.objetivo.dt.month, anio=lambda x: x.objetivo.dt.year)
M20 = DET3[DET3.anio != 2020].groupby("mes").mase.mean()
mayo_s20, nov_s20, resto_s20 = M20.loc[5], M20.loc[11], M20.drop([5, 11]).mean()
MASE_ANIO = pd.read_csv(R / "mase_anio_objetivo.csv", index_col=0).mean(axis=1)
mase_2020, mase_otros = MASE_ANIO.loc[2020], MASE_ANIO.drop(2020).mean()
assert mase_2020 > 1.5 * mase_otros and M20.idxmax() in (5, 11)
assert "Naturaleza_Accidente_ATROPELLO" in list(SH["top"])[:10] and "Causa_Accidente_VELOCIDAD EXCESIVA" in list(SH["top"])[:10] and len(SH["top"]) == 10
ALERTAS = CMF[0][2] + CMF[1][2] + CMF[2][2]
cal = lambda a, b: "superior" if a > b else "inferior"
aj_lg = AJ.loc["LightGBM"]
aj_mejor = AJ["F1 macro"].idxmax()

# ------------------------------------------------------------------ correcciones a los capítulos 1 a 3
FIX = {
    "CH1_MOTIVACION": [
        ("De los siniestros contabilizados entre 2024 y 2026, aproximadamente la mitad produjo al menos una persona lesionada, mientras que algo más del cuatro por ciento tuvo un desenlace mortal.",
         f"De los siniestros contabilizados entre 2024 y 2025, el {pc(CL['Lesionados'] / NV)} produjo personas lesionadas y el {pc(CL['Fallecido'] / NV)} tuvo un desenlace mortal."),
    ],
    "CH2_CONTEXTO": [
        ("El registro de siniestros supera los 54 000 casos entre 2024 y 2026, un volumen suficiente",
         f"El registro de siniestros contiene {n(NT)} casos entre 2024 y 2025, el periodo consolidado que se usa en este trabajo, un volumen suficiente"),
    ],
    "CH2_ESTADO": [
        ("No se trata de una revisión sistemática exhaustiva, por lo que en las siguientes entregas se ampliará con búsquedas en bases de datos académicas.",
         "Se trata de una revisión dirigida a los trabajos de referencia del área y no de una revisión sistemática exhaustiva."),
    ],
    "CH3_METODO": [
        ("El trabajo seguirá la metodología CRISP-DM", "El trabajo sigue la metodología CRISP-DM"),
        ("La comprensión de los datos consistirá", "La comprensión de los datos consiste"),
        ("se analizarán la tendencia", "se analizan la tendencia"),
        ("la variable objetivo se construirá con tres niveles", "la variable objetivo se construye con tres niveles"),
        ("Los registros de siniestros y de personas se enlazan mediante el identificador de la inspección, lo que permite derivar la gravedad de cada siniestro a partir del tipo de daño registrado y del resultado de las personas involucradas.",
         "La gravedad de cada siniestro se deriva del campo de tipo de daño del registro de siniestros, mientras que el registro de personas se emplea únicamente para describir el contexto y no como predictor."),
        ("los 54 203 siniestros registrados entre 2024 y 2026", f"los {n(NT)} siniestros registrados entre 2024 y 2025"),
        ("(27 295 casos, el 50,4 %)", f"({n(T['PERSONALES'])} casos, el {pc(T['PERSONALES'] / NT)})"),
        ("(13 697, el 25,3 %)", f"({n(T['MATERIALES LEVES'])}, el {pc(T['MATERIALES LEVES'] / NT)})"),
        ("(10 767, el 19,9 %)", f"({n(T['MATERIALES CONSIDERABLES'])}, el {pc(T['MATERIALES CONSIDERABLES'] / NT)})"),
        ("(2 405, el 4,4 %)", f"({n(T['FALLECIDO'])}, el {pc(T['FALLECIDO'] / NT)})"),
        ("Los 39 casos restantes están pendientes de averiguación y se excluirán. Las dos categorías de daños materiales se agruparán",
         f"Los {T.get('SOBREAVERIGUAR', 0)} casos restantes están pendientes de averiguación y se excluyen. Las dos categorías de daños materiales se agrupan"),
        ("el 45,1 %, el 50,4 % y el 4,4 %", f"el {pc(CL['Materiales'] / NV)}, el {pc(CL['Lesionados'] / NV)} y el {pc(CL['Fallecido'] / NV)}"),
        ("Las variables predictoras se limitarán a las que se conocen en el momento del siniestro o inmediatamente después, para evitar fugas de información. Se derivarán variables temporales, como la franja horaria, el día de la semana y los días festivos, y se agruparán las categorías poco frecuentes. Los valores ausentes se tratarán como una categoría propia o mediante imputación, según el caso.",
         "Las variables predictoras se limitan a las que se conocen en el lugar del siniestro, para evitar fugas de información. Se derivan variables temporales como la hora, el mes, el día de la semana y un indicador de fin de semana, y se agrupan las categorías poco frecuentes. Los valores ausentes se tratan como una categoría propia en las variables categóricas y mediante imputación por mediana con indicador de ausencia en las numéricas."),
        ("los registros de personas fallecidas se agregarán por mes para obtener la serie temporal. Se generarán variables de retardo, medias móviles e indicadores de calendario para los modelos de aprendizaje automático. En ambas tareas se eliminarán los datos personales que no sean necesarios y se trabajará",
         "los registros de personas fallecidas se agregan por mes para obtener la serie temporal. Se generan variables de retardo e indicadores de calendario para los modelos de aprendizaje automático. En ambas tareas se eliminan los datos personales que no sean necesarios y se trabaja"),
        ("se compararán una regresión logística multinomial como referencia, un bosque aleatorio, XGBoost, LightGBM, CatBoost y un perceptrón multicapa. Cada algoritmo se entrenará con tres estrategias frente al desbalance: sin tratamiento, con pesos de clase y con sobremuestreo SMOTE aplicado solo al conjunto de entrenamiento. Los hiperparámetros se ajustarán",
         "se comparan una regresión logística multinomial como referencia, un bosque aleatorio, XGBoost, LightGBM, CatBoost y un perceptrón multicapa. Cada algoritmo se entrena con tres estrategias frente al desbalance: sin tratamiento, con pesos de clase y con sobremuestreo SMOTE aplicado solo al conjunto de entrenamiento. Los hiperparámetros se ajustan"),
        ("se compararán un modelo ingenuo estacional como referencia, suavizado exponencial, ARIMA estacional, Prophet, un modelo de aumento de gradiente sobre variables de retardo y una red de memoria a corto y largo plazo. La implementación se realizará en Python con las bibliotecas scikit-learn (Pedregosa et al., 2011), XGBoost, LightGBM, CatBoost, statsmodels, Prophet y SHAP. El código se mantendrá",
         "se comparan un modelo ingenuo estacional como referencia, suavizado exponencial, ARIMA estacional, Prophet, un modelo de aumento de gradiente sobre variables de retardo y una red de memoria a corto y largo plazo. La implementación se realiza en Python con las bibliotecas scikit-learn (Pedregosa et al., 2011), XGBoost, LightGBM, CatBoost, imbalanced-learn, statsmodels, Prophet, PyTorch y SHAP. El código se mantiene"),
        ("utilizará una partición temporal", "utiliza una partición temporal"),
        ("Las métricas serán la precisión", "Las métricas son la precisión"),
        ("La métrica principal será el F1 macro y se prestará atención particular a la exhaustividad de la clase con personas fallecidas. Las diferencias entre modelos se contrastarán con pruebas estadísticas apropiadas sobre los resultados de las particiones.",
         "El criterio principal de selección es el F2 de la clase con personas fallecidas, complementado con el F1 macro como medida global y con el área bajo la curva de precisión-exhaustividad (AP). Las diferencias entre modelos se contrastan con pruebas estadísticas apropiadas y con varias semillas aleatorias."),
        ("seguirá un esquema de origen móvil", "sigue un esquema de origen móvil"),
        ("Las métricas serán el error absoluto medio", "Las métricas son el error absoluto medio"),
        ("ya que un valor inferior a uno indica que el modelo evaluado lo supera",
         "ya que un valor inferior a uno indica que el modelo evaluado comete menos error que el pronóstico ingenuo estacional medido sobre los datos de entrenamiento"),
        ("se calcularán los valores SHAP para obtener la importancia global de las variables y el sentido de su efecto, y se discutirán frente a la literatura.",
         "se calculan los valores SHAP para obtener la importancia global de las variables (magnitud de su contribución) y se discuten frente a la literatura."),
        ("que se excluirán del conjunto de datos de trabajo. Solo se utilizarán variables no identificativas y los resultados se presentarán",
         "que se excluyen del conjunto de datos de trabajo. Solo se utilizan variables no identificativas y los resultados se presentan"),
        ("estará anonimizado", "está anonimizado"),
        ("El código se pondrá a disposición de la universidad para su evaluación, ya sea mediante un repositorio accesible solo durante el periodo de revisión o mediante un archivo comprimido.",
         "El código se pone a disposición de la universidad para su evaluación mediante un repositorio accesible únicamente durante el periodo de revisión."),
    ],
}


def aplicar_fix():
    for nombre, lista in FIX.items():
        cont = getattr(b1, nombre)
        for old, new in lista:
            hits = 0
            for k, item in enumerate(cont):
                if item[0] == "N" and old in item[1]:
                    cont[k] = (item[0], item[1].replace(old, new))
                    hits += 1
            assert hits == 1, f"no se encontró en el texto de la Entrega 1 ({nombre}): {old}"
    # Actualizar fila 2026* y nota al pie de la Tabla 1 en CH2_CONTEXTO con la extracción del 5 de diciembre de 2026
    for k, item in enumerate(b1.CH2_CONTEXTO):
        if item[0] == "TABLE":
            _, cap, hdr, rows, src = item
            rows = [r if r[0] != "2026*" else ["2026*", "1 383", n(I["n_fuera"]), "35 051"] for r in rows]
            src = "Elaboración propia a partir de la base de datos consolidada por el ONASEVI. * Datos parciales, hasta el 2 de diciembre de 2026 (excluidos del periodo de estudio)."
            b1.CH2_CONTEXTO[k] = ("TABLE", cap, hdr, rows, src)
            break


# ------------------------------------------------------------------ resumen y abstract
rec_f, pre_f = UF["Exhaustividad fallecido (umbral)"], UF["Precisión fallecido (umbral)"]
RESUMEN = (f"La siniestralidad vial es un problema de salud pública en El Salvador cuyos registros se aprovechan sobre todo de forma descriptiva. Este trabajo tiene como objetivo comparar de forma rigurosa modelos de aprendizaje automático y estadísticos con registros oficiales del ONASEVI en dos tareas: clasificar la gravedad de {n(NV)} siniestros registrados en 2024 y 2025, y pronosticar el número mensual de personas fallecidas entre 2008 y 2025. "
           f"El estudio se cierra en 2025 porque los registros de 2026 no están consolidados. Con partición temporal, cinco semillas, ajuste de hiperparámetros y un umbral basado en F2, el modelo final ({ALG_FINAL} con pesos de clase) detecta el {pc(rec_f, 0)} de los siniestros mortales, frente al {pc(base['Exhaustividad fallecido'], 0)} de la regresión logística de referencia, con un F1 macro de {d(UF['F1 macro (umbral)'], 2)}. "
           f"En el pronóstico, Prophet obtiene el menor error (MASE de {d(PRON.loc['Prophet', 'MASE'], 2)}), sin diferencia significativa con SARIMA ni con el suavizado exponencial, y la red LSTM no supera al pronóstico ingenuo.")
ABSTRACT = (f"Road traffic crashes are a public health problem in El Salvador, and official records are mostly used descriptively. This work aims to rigorously compare machine learning and statistical models, with the goal of supporting road safety prevention, using official records from the Salvadoran road safety observatory (ONASEVI) on two tasks: classifying the severity of {n(NV).replace(' ', ',')} crashes recorded in 2024 and 2025, and forecasting the monthly number of road deaths between 2008 and 2025. "
            f"The study ends in 2025 because 2026 records are not yet consolidated. With a temporal split, five seeds, hyperparameter tuning and an F2-based threshold, the final model (class-weighted {ALG_FINAL}) detects {pc(rec_f, 0)} of fatal crashes, compared to {pc(base['Exhaustividad fallecido'], 0)} for the logistic regression baseline, achieving a macro F1 of {d(UF['F1 macro (umbral)'], 2).replace(',', '.')}. "
            f"For monthly forecasting, Prophet achieves the lowest error (MASE of {d(PRON.loc['Prophet', 'MASE'], 2).replace(',', '.')}), with no significant difference from SARIMA or exponential smoothing, and the LSTM does not beat the naive forecast.")
assert 150 <= len(RESUMEN.split()) <= 300 and 150 <= len(ABSTRACT.split()) <= 300, (len(RESUMEN.split()), len(ABSTRACT.split()))
FRONT_RESUMEN = [("N", RESUMEN), ("N", "Palabras clave: seguridad vial, siniestros de tránsito, aprendizaje automático, predicción de gravedad, series temporales.")]
FRONT_ABSTRACT = [("N", ABSTRACT), ("N", "Keywords: road safety, traffic crashes, machine learning, injury severity prediction, time series forecasting.")]

CH1_ESTRUCTURA = [
    ("N", "El documento se organiza en siete capítulos. Este primer capítulo presenta la motivación y el planteamiento del trabajo. El capítulo 2 describe el contexto del problema, los datos disponibles y revisa el estado del arte sobre predicción de siniestralidad vial: modelos estadísticos, aprendizaje automático para la gravedad, tratamiento del desbalance, interpretabilidad, pronóstico de series temporales y estudios en América Latina. El capítulo 3 establece el objetivo general, los objetivos específicos y la metodología de trabajo."),
    ("N", "Los capítulos 4, 5 y 6 corresponden a la contribución, al tratarse de una comparativa de soluciones. El capítulo 4 plantea la comparativa: el problema, las alternativas evaluadas, los datos, los criterios de éxito y el protocolo experimental. El capítulo 5 desarrolla la comparativa y presenta los resultados de la clasificación de la gravedad y del pronóstico mensual, incluidos el ajuste de hiperparámetros, la elección del umbral de decisión, las pruebas estadísticas y el contraste de las explicaciones que se habían planteado como hipótesis. El capítulo 6 discute y analiza esos resultados frente a los objetivos y a la literatura. El capítulo 7 recoge las conclusiones y las líneas de trabajo futuro."),
    ("N", "Al final se incluyen las referencias bibliográficas, cuatro anexos (código fuente y datos, declaración de uso de inteligencia artificial, resultados complementarios y descripción de las variables) y un índice de acrónimos."),
]

# ------------------------------------------------------------------ capítulo 4
TXT_MENS = (f"El registro mensual completo (Figura {{{{F:consol}}}} y Tabla {{{{T:mensual}}}}) muestra que la proporción de siniestros con solo daños materiales se mueve entre el {d(C['mat_pct_2024_25_min'], 1)} % y el {d(C['mat_pct_2024_25_max'], 1)} % durante todos los meses de 2024 y 2025. "
            f"En enero de 2026 es del {d(C['mat_pct_2026_1'], 1)} %, en febrero cae al {d(C['mat_pct_2026_2'], 1)} % y en noviembre es de solo el {d(C['mat_pct_2026_11'], 1)} %. La caída de la proporción se debe sobre todo a que desaparecen los siniestros de solo daños materiales, y solo en parte a un aumento de los demás: de febrero a noviembre de 2026 se registran en promedio {n(C['les_media_mes_2026_2'])} siniestros con lesionados al mes, frente a {n(C['les_media_mes_2025'])} en 2025, y {d(C['fall_media_mes_2026_2'], 0)} con personas fallecidas, frente a {d(C['fall_media_mes_2025'], 0)}. "
            f"Los siniestros de solo daños materiales pasan de {n(C['mat_media_mes_2025'])} al mes en 2025 a {n(C['mat_media_mes_2026_2'])} en 2026.")
TXT_CARGA = (f"La fecha de creación de los registros en la base permite precisar el momento del cambio. Un solo lote creado el {CARGA['fecha_lote'][8:]} de febrero de 2026 contiene {n(CARGA['n_lote'])} siniestros, el {pc(CARGA['pct_lote'] / 100, 0)} de la extracción, con fechas de accidente hasta el {CARGA['lote_fecha_acc_max'][8:]} de febrero de 2026 y un {d(CARGA['lote_mat_pct'], 1)} % de daños materiales. "
             f"Los {n(CARGA['n_post'])} registros creados después de ese lote, que casi siempre corresponden a siniestros posteriores al 10 de febrero, tienen un {d(CARGA['post_desde_2026_02_11_mat_pct'], 1)} % de daños materiales. El cambio de composición coincide, por tanto, con el paso del registro histórico migrado a los registros ingresados de forma directa. Los datos no permiten saber si los siniestros de solo daños materiales se están registrando con otro criterio o si están pendientes de carga; en cualquiera de los dos casos, los datos de 2026 no son comparables con los anteriores.")

CH4 = [
    ("N", "Este capítulo plantea la comparativa que se desarrolla en el capítulo 5. Se concretan el problema, las alternativas que se evalúan, los datos disponibles, los criterios de éxito y el protocolo experimental. Los objetivos y la metodología general se establecieron en el capítulo 3; aquí se detallan las decisiones que se han tomado al llevarlos a la práctica, incluidas las que surgieron al analizar los datos y los resultados intermedios."),
    ("H2", "Problema y alternativas evaluadas"),
    ("N", "El problema se divide en dos tareas. En la primera, a partir de las circunstancias conocidas en el lugar del siniestro, se predice su gravedad con tres niveles: solo daños materiales, personas lesionadas y personas fallecidas. En la segunda se pronostica el número mensual de personas fallecidas, de uno a doce meses vista. La Tabla {{T:alt}} resume las alternativas. En clasificación se comparan seis algoritmos, de los cuales la regresión logística actúa como referencia estadística, con tres estrategias frente al desbalance de clases y, después, con ajuste de hiperparámetros y de umbral de decisión. En pronóstico se comparan cinco modelos, entre ellos una red LSTM, frente a un pronóstico ingenuo estacional."),
    ("TABLE", "Alternativas evaluadas en cada tarea.",
     ["Tarea", "Alternativas", "Referencia"],
     [["Clasificación de la gravedad", "Regresión logística multinomial, bosque aleatorio (Breiman, 2001), XGBoost (Chen y Guestrin, 2016), LightGBM (Ke et al., 2017), CatBoost (Prokhorenkova et al., 2018) y perceptrón multicapa. Estrategias: sin tratamiento, pesos de clase y SMOTE (Chawla et al., 2002). Ajuste de hiperparámetros y de umbral de decisión.", "Regresión logística sin tratamiento"],
      ["Pronóstico mensual de fallecidos", "Suavizado exponencial con tendencia amortiguada, SARIMA, Prophet (Taylor y Letham, 2018), LightGBM con retardos y red de memoria a corto y largo plazo (LSTM) (Hochreiter y Schmidhuber, 1997).", "Ingenuo estacional"]],
     "Fuente: Elaboración propia.", "alt"),
    ("N", "La selección sigue la lógica de la literatura revisada en el capítulo 2. Los métodos de aumento de gradiente suelen ser los más competitivos con datos tabulares de siniestros (Parsa et al., 2020), y la regresión logística es la referencia habitual frente a la cual se mide la mejora de los modelos de aprendizaje automático (Abdel-Aty y Abdelwahab, 2004; Iranitalab y Khattak, 2017). En el pronóstico, los métodos estadísticos clásicos y los de aprendizaje automático se comparan sobre la misma serie porque la evidencia sobre cuál rinde mejor no es concluyente (Makridakis et al., 2018). La red LSTM se incluye por ser la alternativa de aprendizaje profundo más usada en series temporales, aunque su rendimiento con series cortas es incierto (Hewamalage et al., 2021)."),
    ("H2", "Datos"),
    ("N", f"Los datos proceden de la base de datos de la Policía Nacional Civil consolidada por el ONASEVI, a la que se accedió mediante una consulta de solo lectura. La última extracción se hizo el {FECHA_EXTRACCION} y contiene {n(C['total_extraccion'])} siniestros con fecha de accidente hasta el {C['fecha_max_extraccion'][8:].lstrip('0')} de diciembre de 2026. Se utilizan tres tablas, descritas en la Tabla {{{{T:tablas}}}}. Del registro de siniestros se descartan los registros eliminados. Para la serie de personas fallecidas se utiliza el registro de personas fallecidas, que se remonta a 2008."),
    ("TABLE", "Tablas de la base de datos utilizadas.",
     ["Tabla", "Registros", "Uso"],
     [["Siniestros", n(NT) + " (2024 y 2025)", "Variable objetivo (tipo de daño) y variables predictoras de la clasificación"],
      ["Personas", n(I["personas_total"]) + " (2024 y 2025)", "Descripción del contexto; no se usa como predictor"],
      ["Personas fallecidas", n(SE["total"]) + " (2008 a 2025)", "Serie mensual del pronóstico"]],
     "Fuente: Elaboración propia a partir de la base de datos del ONASEVI.", "tablas"),
    ("N", f"El periodo de estudio de la clasificación es el comprendido entre el 1 de enero de 2024 y el 31 de diciembre de 2025, que suma {n(NT)} siniestros, de los cuales {n(T.get('SOBREAVERIGUAR', 0))} están pendientes de averiguación y se excluyen. Los {n(I['n_fuera'])} siniestros de 2026 quedan fuera del estudio principal por las razones que se exponen en el apartado 5.1 y se usan únicamente en un análisis de sensibilidad. Este cierre responde a la prioridad que se estableció en la primera ronda de experimentos: confirmar si el cambio en la composición del conjunto de prueba reflejaba un registro incompleto y, en ese caso, cerrar el periodo en una fecha con datos consolidados."),
    ("N", f"En cumplimiento de las condiciones de uso, el conjunto de trabajo es una extracción anonimizada. Se excluyen el nombre, el número de documento de identidad, la placa, los números de licencia, las direcciones y las coordenadas. El número de licencia del responsable se sustituye por un indicador de si se registró. El identificador de la inspección, necesario para enlazar tablas, se sustituye por un código irreversible. Las variables predictoras son {I['n_vars']} y se limitan a las que se conocen en el lugar del siniestro: tipo y causa del siniestro, ubicación administrativa, características de la vía y del entorno, maniobra, datos del vehículo y del conductor responsable, grados de alcohol y variables derivadas de la fecha y la hora (Anexo D). Se excluyen el resultado de las personas, el tipo de daño y el campo que indica si el responsable fue detenido, porque este último es una consecuencia del siniestro y podría filtrar la gravedad hacia el modelo."),
    ("H2", "Criterios de éxito y medidas"),
    ("N", "La Tabla {{T:criterios}} recoge las medidas y los criterios con que se juzga cada tarea. Como la clase de personas fallecidas es muy minoritaria, la exactitud global sería engañosa. El F1 macro, que da el mismo peso a las tres clases, se mantiene como medida global, pero el criterio que decide qué modelo se elige es el F2 de la clase «fallecido». El uso previsto de un clasificador de gravedad es priorizar la atención a los siniestros que pueden ser mortales; en ese uso no detectar un siniestro mortal tiene un coste mayor que una falsa alarma. El F2 pondera la exhaustividad el doble que la precisión y expresa esa asimetría (Elkan, 2001; Lipton et al., 2014). Se informan además la precisión y la exhaustividad de la clase, y el área bajo la curva de precisión-exhaustividad (AP), que no depende del umbral y es más informativa que la curva ROC con clases muy desbalanceadas (Saito y Rehmsmeier, 2015)."),
    ("TABLE", "Medidas y criterios de éxito.",
     ["Tarea", "Medidas", "Criterio de éxito"],
     [["Clasificación", "F2 de la clase «fallecido» (criterio de decisión), F1 macro, exactitud balanceada, exhaustividad, precisión y AP de la clase «fallecido», matriz de confusión", "Superar con significación estadística a la regresión logística sin tratamiento y detectar al menos la mitad de los siniestros mortales"],
      ["Pronóstico", "Error absoluto medio (MAE), raíz del error cuadrático medio (RMSE) y error absoluto escalado medio (MASE)", "Menor error que el ingenuo estacional, con significación estadística (Diebold-Mariano)"],
      ["Interpretabilidad", "Media del valor absoluto de SHAP por variable (Lundberg y Lee, 2017)", "Variables coherentes con los factores de riesgo de la literatura"]],
     "Fuente: Elaboración propia.", "criterios"),
    ("H2", "Configuración de los modelos"),
    ("N", "Las Tablas {{T:cfgclf}} y {{T:cfgpron}} describen la configuración de partida de cada modelo. En la clasificación son valores por defecto o razonables fijos; en la fase de ajuste se sustituyen por los que elige la búsqueda aleatoria (Anexo C). En el pronóstico, las especificaciones de los modelos estadísticos se fijaron de antemano y no se reajustan en cada origen más que en sus parámetros."),
    ("TABLE", "Configuración de partida de los modelos de clasificación.",
     ["Modelo", "Configuración"],
     [["Regresión logística", "Multinomial, regularización L2 con C = 1, hasta 500 iteraciones"],
      ["Bosque aleatorio", "300 árboles, mínimo de 3 observaciones por hoja"],
      ["XGBoost", "300 árboles, profundidad máxima 6, tasa de aprendizaje 0,1, submuestreo de filas y columnas del 80 %"],
      ["LightGBM", "300 árboles, 63 hojas, tasa de aprendizaje 0,05, submuestreo de filas y columnas del 80 %"],
      ["CatBoost", "300 iteraciones, profundidad 6, tasa de aprendizaje 0,1"],
      ["Perceptrón multicapa", "Dos capas ocultas (64 y 32 neuronas), parada temprana, hasta 100 épocas"]],
     "Fuente: Elaboración propia.", "cfgclf"),
    ("TABLE", "Configuración de los modelos de pronóstico.",
     ["Modelo", "Configuración"],
     [["Ingenuo estacional", "Repite el valor del mismo mes del año anterior"],
      ["Suavizado exponencial", "Holt-Winters con tendencia amortiguada y estacionalidad aditiva de 12 meses"],
      ["SARIMA", "Orden (1, 1, 1) con componente estacional (0, 1, 1) de periodo 12"],
      ["Prophet", "Estacionalidad anual; sin componentes semanal ni diario"],
      ["LightGBM con retardos", "Doce retardos y el mes del año como variables; 200 árboles de 8 hojas; predicción recursiva"],
      ["LSTM", "Una capa de 32 unidades sobre la ventana de 12 meses (valor estandarizado y codificación cíclica del mes) y una capa densa que predice los 12 horizontes a la vez; Adam, 250 épocas; promedio de tres inicializaciones"]],
     "Fuente: Elaboración propia.", "cfgpron"),
    ("H2", "Protocolo experimental"),
    ("N", f"En la clasificación se ordenan los siniestros por fecha y se usa el 80 % más antiguo para entrenar ({n(SP['n_train'])} siniestros) y el 20 % más reciente para probar ({n(SP['n_test'])}, desde el {SP['fecha_corte'][8:].lstrip('0')} de {mes_nombre[int(SP['fecha_corte'][5:7])]} de {SP['fecha_corte'][:4]}). La partición temporal reproduce el uso real, en el que el modelo predice hechos posteriores a los que conoce. Las variables categóricas se codifican con variables indicadoras, y las categorías con menos de 100 casos se agrupan. Las numéricas se imputan con la mediana y se estandarizan. El preprocesamiento se ajusta solo con el conjunto de entrenamiento, y SMOTE se aplica únicamente a este conjunto."),
    ("N", f"Cada combinación de algoritmo y estrategia se entrena con {NSEM} semillas aleatorias (42 a 46) y se informa la media y la desviación típica. Los hiperparámetros se ajustan con búsqueda aleatoria (Bergstra y Bengio, 2012) y validación cruzada temporal de tres pliegues dentro del conjunto de entrenamiento, con el F1 macro como criterio. Para elegir el umbral de decisión de la clase «fallecido» se reserva el último 20 % del entrenamiento como validación interna: se busca el umbral que maximiza el F2 en ese tramo y se aplica después al conjunto de prueba, que no interviene en ninguna decisión. El modelo final es el candidato con mayor F2 en la validación interna."),
    ("N", "Las diferencias entre modelos de clasificación se contrastan con la prueba exacta de McNemar (McNemar, 1947; Dietterich, 1998) sobre los aciertos de cada par, tanto en todas las clases como solo en los siniestros mortales, y con un bootstrap pareado de 1 000 remuestreos (Efron, 1979) para el F1 macro y la exhaustividad de la clase «fallecido». Los valores de p se corrigen con el método de Holm (Holm, 1979)."),
    ("N", f"En el pronóstico se utiliza una validación con origen móvil (Hyndman y Athanasopoulos, 2021). El primer origen deja 120 meses de entrenamiento, hasta diciembre de 2017, y en cada origen se reajusta el modelo y se predicen los siguientes 12 meses. La tabla principal usa un origen cada seis meses ({I['pron']['n_origenes']} orígenes), para que sea comparable con la primera ronda de experimentos, y las pruebas estadísticas usan un origen cada mes ({I['pron']['n_origenes_todos']} orígenes). El MASE se escala con el error medio del pronóstico ingenuo estacional en los datos de entrenamiento de cada origen. Los modelos se comparan con la prueba de Diebold-Mariano (Diebold y Mariano, 1995) con la corrección de Harvey et al. (1997) y varianza de Newey y West (1987) con 11 retardos, porque los horizontes de orígenes consecutivos se solapan, y se acompaña de la prueba de rangos con signo de Wilcoxon (1945) como referencia no paramétrica, teniendo en cuenta que esta última no corrige la autocorrelación por solapamiento."),
]

CH4 += [
    ("H2", "Reproducibilidad y entorno"),
    ("N", "Todos los experimentos se ejecutan en un único cuaderno que lee los datos anonimizados, entrena y evalúa los modelos con las semillas indicadas, y guarda las cifras y las figuras que se citan en los capítulos 5 y 6. Un segundo programa genera este documento a partir de esas salidas, de modo que las cifras del texto no se transcriben a mano. Si un resultado cambia al volver a ejecutar el cuaderno, el generador del documento comprueba las conclusiones cualitativas que el texto da por ciertas (por ejemplo, qué modelo de pronóstico obtiene el menor error) y se detiene si dejan de cumplirse. La Tabla {{T:soft}} recoge las versiones de las bibliotecas utilizadas."),
    ("TABLE", "Entorno de software.",
     ["Componente", "Versión"],
     [["Python", "3.14"], ["scikit-learn", "1.9"], ["XGBoost", "3.4"], ["LightGBM", "4.7"], ["CatBoost", "1.2"], ["imbalanced-learn", "0.14"],
      ["statsmodels", "0.15"], ["Prophet", "1.5"], ["PyTorch (CPU)", "2.15"], ["SHAP", "0.54"], ["pandas / NumPy / SciPy", "3.1 / 2.5 / 1.18"]],
     "Fuente: Elaboración propia.", "soft"),
    ("N", "La extracción de datos se hizo mediante una consulta de solo lectura, con el acceso por red privada virtual del ONASEVI. Los datos anonimizados que se usan en los experimentos se guardan en archivos de texto separados por comas, de modo que el cuaderno puede ejecutarse sin acceso a la base original. La semilla aleatoria se fija en todos los pasos que la admiten; aun así, el entrenamiento paralelo de los modelos de árboles puede producir diferencias en la tercera cifra decimal entre ejecuciones, por lo que las conclusiones del texto se apoyan en las diferencias entre modelos que superan esa variabilidad."),
]

# ------------------------------------------------------------------ capítulo 5
ap = SMI["ap"]
tr_mat, te_mat = SP["train_mat_pct"], SP["test_mat_pct"]
fall_ic = UF
rec_def = lg_def["Exhaustividad fallecido"]
tab_sel = UM.sort_values("F2 validación", ascending=False)
pf = PT.set_index(["A", "B"])
p_fin_lr = pf.loc[("Final (umbral)", "Regresión logística (referencia)")]
p_fin_lg = pf.loc[("Final (umbral)", "LightGBM afinado, argmax")]
p_fin_xg = pf.loc[("Final (umbral)", "XGBoost afinado, argmax")]
p_fin_e2 = pf.loc[("Final (umbral)", "LightGBM, pesos (por defecto)")]
mejor_tab = CLF.sort_values("F1 macro", ascending=False).reset_index(drop=True)
GB_sin = CLF[(CLF.Estrategia == "Sin tratamiento") & CLF.Modelo.isin(["XGBoost", "LightGBM", "CatBoost"])]
SENS_DROP = SEN["f1_macro_consol"] - SEN["f1_macro"]
top5 = ", ".join(nice(k) for k in list(SH["top"])[:5])
rel = PRON["MAE"] / PRON.loc["Ingenuo estacional", "MAE"]
PROPH_H = int((MASEH.idxmin(axis=1) == "Prophet").sum())
pmin = lambda g: f"{g:.3f}".replace(".", ",") if g >= 0.001 else "< 0,001"
mens_rows = [[str(k), n(r["Materiales"]), n(r["Lesionados"]), n(r["Fallecido"]), n(r["Total"]), d(r["% materiales"], 1) + " %"] for k, r in MENS.loc["2025-07":"2026-11"].iterrows()]

CH5 = [
    ("N", f"Este capítulo presenta el desarrollo de la comparativa con los datos y el protocolo del capítulo anterior. Todos los experimentos se ejecutaron en un único cuaderno que genera las cifras y las figuras que se citan. En primer lugar se describe el periodo de estudio y se analiza la consolidación de los datos. Después se presentan los resultados de la clasificación, desde los modelos con hiperparámetros por defecto hasta el modelo final con umbral de decisión, las pruebas estadísticas y el contraste de las explicaciones que quedaron abiertas en la primera ronda. El capítulo termina con el pronóstico mensual. La interpretación de conjunto se desarrolla en el capítulo 6."),
    ("H2", "Comprensión de los datos y periodo de estudio"),
    ("N", f"El registro contiene {n(I['siniestros_por_anio']['2024'])} siniestros en 2024 y {n(I['siniestros_por_anio']['2025'])} en 2025, hasta el 31 de diciembre, que son los que forman el periodo de estudio. La Tabla {{{{T:dano}}}} muestra la distribución del tipo de daño. Al agrupar los dos niveles de daños materiales, las tres clases de la variable objetivo suman {n(CL['Materiales'])} siniestros con daños materiales ({pc(CL['Materiales'] / NV)}), {n(CL['Lesionados'])} con personas lesionadas ({pc(CL['Lesionados'] / NV)}) y {n(CL['Fallecido'])} con personas fallecidas ({pc(CL['Fallecido'] / NV)}). La clase de interés es, por tanto, claramente minoritaria."),
    ("TABLE", "Distribución del tipo de daño de los siniestros del periodo de estudio (2024 y 2025).",
     ["Tipo de daño", "Siniestros", "Porcentaje"],
     [[k.capitalize(), n(v), pc(v / NT)] for k, v in T.items()],
     "Fuente: Elaboración propia a partir de la base de datos del ONASEVI.", "dano"),
    ("N", "Entre las variables del conductor responsable hay un volumen importante de valores ausentes, como muestra la Tabla {{T:ausentes}}. Esta es una limitación de la calidad del registro. Los valores ausentes se tratan como una categoría propia en las variables categóricas y se imputan con la mediana en las numéricas, añadiendo un indicador de ausencia."),
    ("TABLE", "Variables con mayor proporción de valores ausentes.",
     ["Variable", "Ausentes"],
     [[k, d(v, 1) + " %"] for k, v in list(I["ausentes_top"].items())[:6]],
     "Fuente: Elaboración propia.", "ausentes"),
    ("H3", "Consolidación de los datos de 2026"),
    ("N", "En la primera ronda de experimentos, la partición temporal sobre todos los datos disponibles mostró que los siniestros con lesionados pasaban del 45 % en el entrenamiento al 74 % en la prueba. La hipótesis que se planteó entonces era un registro incompleto de los siniestros recientes de solo daños materiales. Este apartado examina la evidencia."),
    ("N", TXT_MENS),
    ("FIG", "Composición mensual de los siniestros (2024 a noviembre de 2026).", "consolidacion_mensual.png", 15.5, "Fuente: Elaboración propia a partir de la base de datos del ONASEVI.", "consol"),
    ("TABLE", "Siniestros por mes y clase, de julio de 2025 a noviembre de 2026.",
     ["Mes", "Materiales", "Lesionados", "Fallecido", "Total", "% materiales"], mens_rows,
     "Fuente: Elaboración propia a partir de la base de datos del ONASEVI.", "mensual"),
    ("N", TXT_CARGA),
    ("N", "Con esta evidencia se cerró el periodo de estudio el 31 de diciembre de 2025. El corte se hizo en diciembre y no en enero de 2026 porque en enero la proporción de daños materiales ya es inferior al mínimo de los veinticuatro meses anteriores. La confirmación formal de la causa por parte del ONASEVI queda pendiente y se recoge como línea de trabajo futuro. El análisis de sensibilidad del apartado 5.7 cuantifica qué ocurre si se usan los datos de 2026."),
    ("N", f"Con el periodo de estudio cerrado, la partición temporal ya no produce un cambio relevante en la composición de las clases. En el conjunto de entrenamiento los siniestros con lesionados son el {d(SP['train_les_pct'], 1)} % y los de daños materiales el {d(SP['train_mat_pct'], 1)} %; en el de prueba, el {d(SP['test_les_pct'], 1)} % y el {d(SP['test_mat_pct'], 1)} %, respectivamente. Los fallecidos pasan del {d(SP['train_fall_pct'], 1)} % al {d(SP['test_fall_pct'], 1)} %. El conjunto de prueba contiene {n(N_TEST_F)} siniestros mortales, por lo que las medidas de la clase «fallecido» tienen una incertidumbre considerable, que se refleja en los intervalos y en las pruebas."),
    ("N", f"La serie mensual de personas fallecidas tiene {SE['meses']} observaciones, de enero de 2008 a diciembre de 2025, y suma {n(SE['total'])} fallecimientos, con una media de {d(SE['media'], 1)} al mes. El mínimo, {SE['min']} fallecidos, corresponde a abril de 2020, mes de las restricciones de movilidad por la pandemia, y el máximo es de {SE['max']}. La Figura {{{{F:serie}}}} muestra la serie. La fecha que se usa es la de fallecimiento. Si se usara la fecha del accidente, la serie sumaría {n(I['serie_acc']['total'])} personas, y solo {I['serie_acc']['meses_distintos']} meses diferirían, como máximo en {I['serie_acc']['dif_abs_max']} personas, porque casi todas las personas fallecen el mismo mes del accidente."),
    ("FIG", "Serie mensual de personas fallecidas en siniestros viales (2008 a 2025).", "serie_mensual.png", 15.5, "Fuente: Elaboración propia a partir de la base de datos del ONASEVI.", "serie"),

    ("H2", "Clasificación con hiperparámetros por defecto"),
    ("N", f"La Tabla {{{{T:clf}}}} recoge las métricas de las 17 combinaciones de algoritmo y estrategia sobre el conjunto de prueba (media y desviación típica de {NSEM} semillas), ordenadas por F1 macro, y la Figura {{{{F:f1}}}} las resume. La mejor combinación por F1 macro es {mejor_tab.iloc[0]['Modelo']} con {mejor_tab.iloc[0]['Estrategia'].lower()}, con {pm(mejor_tab.iloc[0]['F1 macro'], mejor_tab.iloc[0]['F1 macro (sd)'])}, seguida por {mejor_tab.iloc[1]['Modelo']} con {mejor_tab.iloc[1]['Estrategia'].lower()} ({pm(mejor_tab.iloc[1]['F1 macro'], mejor_tab.iloc[1]['F1 macro (sd)'])}) y por {mejor_tab.iloc[2]['Modelo']} con {mejor_tab.iloc[2]['Estrategia'].lower()} ({pm(mejor_tab.iloc[2]['F1 macro'], mejor_tab.iloc[2]['F1 macro (sd)'])}). La regresión logística de referencia, sin tratamiento, obtiene {pm(base['F1 macro'], base['F1 macro (sd)'])}. Las diferencias entre las tres primeras son del orden de la desviación entre semillas. La Tabla {{{{T:clf2}}}} añade la exactitud balanceada, el F1 de cada clase y el F2 de la clase «fallecido»; con pesos de clase, el F1 de la clase de materiales es el más alto ({d(CLF[CLF.Estrategia == 'Pesos de clase']['F1 materiales'].min(), 2)} a {d(CLF[CLF.Estrategia == 'Pesos de clase']['F1 materiales'].max(), 2)}), el de lesionados es intermedio ({d(CLF[CLF.Estrategia == 'Pesos de clase']['F1 lesionados'].min(), 2)} a {d(CLF[CLF.Estrategia == 'Pesos de clase']['F1 lesionados'].max(), 2)}) y el de la clase «fallecido» es el más bajo ({d(CLF[CLF.Estrategia == 'Pesos de clase']['F1 fallecido'].min(), 2)} a {d(CLF[CLF.Estrategia == 'Pesos de clase']['F1 fallecido'].max(), 2)})."),
    ("TABLE", "Resultados de la clasificación con hiperparámetros por defecto (conjunto de prueba, media ± desviación de cinco semillas).",
     ["Modelo", "Estrategia", "F1 macro", "Exhaust. fallecido", "Precisión fallecido", "AP fallecido"],
     [[r.Modelo, r.Estrategia, pm(r["F1 macro"], r["F1 macro (sd)"]), d(r["Exhaustividad fallecido"], 2), d(r["Precisión fallecido"], 2), d(r["AP fallecido"], 2)] for _, r in mejor_tab.iterrows()],
     "Fuente: Elaboración propia.", "clf"),
    ("FIG", "F1 macro de cada modelo según la estrategia frente al desbalance.", "f1_macro.png", 13.5, "Fuente: Elaboración propia.", "f1"),
    ("TABLE", "Medidas complementarias de la clasificación con hiperparámetros por defecto (conjunto de prueba, media de cinco semillas).",
     ["Modelo", "Estrategia", "Exact. balanceada", "F1 materiales", "F1 lesionados", "F1 fallecido", "F2 fallecido"],
     [[r.Modelo, r.Estrategia, d(r["Exactitud balanceada"]), d(r["F1 materiales"]), d(r["F1 lesionados"]), d(r["F1 fallecido"]), d(r["F2 fallecido"])] for _, r in mejor_tab.iterrows()],
     "Fuente: Elaboración propia.", "clf2"),

    ("N", f"Las estrategias frente al desbalance explican la mayor parte de las diferencias. Sin tratamiento, XGBoost, LightGBM y CatBoost quedan entre {d(GB_sin['F1 macro'].min())} y {d(GB_sin['F1 macro'].max())} de F1 macro y detectan menos del 10 % de los siniestros mortales (exhaustividad máxima de {d(GB_sin['Exhaustividad fallecido'].max(), 2)}). Los pesos de clase suben el F1 macro de LightGBM de {d(clf('LightGBM', 'Sin tratamiento')['F1 macro'])} a {d(lg_def['F1 macro'])} y la exhaustividad de la clase «fallecido» de {d(clf('LightGBM', 'Sin tratamiento')['Exhaustividad fallecido'], 2)} a {d(rec_def, 2)}. En cambio, SMOTE no mejora de forma consistente los modelos de árboles: LightGBM con SMOTE obtiene {d(clf('LightGBM', 'SMOTE')['F1 macro'])}. La regresión logística con pesos de clase o SMOTE detecta la mayor parte de los siniestros mortales ({d(clf('Regresión logística', 'Pesos de clase')['Exhaustividad fallecido'], 2)}), pero con una precisión de {d(clf('Regresión logística', 'Pesos de clase')['Precisión fallecido'], 2)}."),

    ("H2", "Ajuste de hiperparámetros"),
    ("N", f"Se ajustaron cinco algoritmos con búsqueda aleatoria y validación cruzada temporal de tres pliegues, con pesos de clase y F1 macro como criterio. La Tabla {{{{T:hp}}}} indica el número de configuraciones evaluadas y el F1 macro medio de la mejor en validación cruzada; los hiperparámetros elegidos están en el Anexo C. La Tabla {{{{T:afin}}}} compara después cada modelo afinado con el de hiperparámetros por defecto sobre el conjunto de prueba."),
    ("TABLE", "Búsqueda de hiperparámetros con validación cruzada temporal.",
     ["Modelo", "Configuraciones", "F1 macro en validación cruzada"],
     [[m, str(int(r["Configuraciones"])), d(r["F1 macro (VC temporal)"])] for m, r in HP.iterrows()],
     "Fuente: Elaboración propia.", "hp"),
    ("TABLE", "Modelos afinados frente a hiperparámetros por defecto, con pesos de clase (conjunto de prueba).",
     ["Modelo", "F1 macro por defecto", "F1 macro afinado", "Exhaust. fallecido", "Precisión fallecido", "AP fallecido"],
     [[m, d(r["F1 macro (defecto)"]), pm(r["F1 macro"], r["F1 macro (sd)"]), d(r["Exhaustividad fallecido"], 2), d(r["Precisión fallecido"], 2), d(r["AP fallecido"], 2)] for m, r in AJ.iterrows()],
     "Fuente: Elaboración propia.", "afin"),
    ("FIG", "F1 macro por semilla de los modelos con pesos de clase, con hiperparámetros por defecto y afinados.", "semillas_f1.png", 14, "Fuente: Elaboración propia.", "semillas"),
    ("N", f"La Figura {{{{F:semillas}}}} muestra que la variabilidad entre semillas es pequeña (del orden de milésimas) en comparación con las diferencias entre configuraciones. El ajuste no mejora de forma general el F1 macro en la prueba. En LightGBM el F1 macro afinado ({pm(aj_lg['F1 macro'], aj_lg['F1 macro (sd)'])}) es {cal(aj_lg['F1 macro'], aj_lg['F1 macro (defecto)'])} al de los hiperparámetros por defecto ({d(aj_lg['F1 macro (defecto)'])}). La búsqueda optimiza el F1 macro de la validación cruzada, que se calcula sobre tramos más antiguos del entrenamiento, y las configuraciones elegidas son más conservadoras que las de partida (tasas de aprendizaje bajas, árboles pequeños y regularización). Estas diferencias entre el rendimiento en validación cruzada y en prueba indican que el margen de mejora por hiperparámetros es pequeño frente a la variabilidad temporal de los datos. El AP de la clase «fallecido» sí permanece en un rango estrecho entre los modelos de árboles ({d(AJ.loc[['XGBoost', 'LightGBM', 'CatBoost', 'Bosque aleatorio'], 'AP fallecido'].min(), 2)} a {d(AJ.loc[['XGBoost', 'LightGBM', 'CatBoost', 'Bosque aleatorio'], 'AP fallecido'].max(), 2)}), lo que indica que todos ordenan los siniestros por riesgo de forma parecida."),

    ("H2", "Criterio de decisión y umbral para la clase «fallecido»"),
    ("N", f"El criterio que decide es el F2 de la clase «fallecido» (apartado 4.3). Para cada candidato, el umbral sobre la probabilidad de «fallecido» se eligió en la validación interna, y el modelo final es el de mayor F2 en ese tramo. La Tabla {{{{T:umbral}}}} muestra los candidatos ordenados por el F2 de validación, junto con su rendimiento en prueba con el umbral elegido y con la regla del argumento máximo (la clase de mayor probabilidad)."),
    ("TABLE", "Candidatos con umbral de decisión elegido en validación (conjunto de prueba, media de cinco semillas).",
     ["Candidato", "Umbral", "F2 valid.", "Exhaust.", "Precisión", "F2 prueba", "F1 macro", "F2 argmax"],
     [[c, d(r["umbral"], 2), d(r["F2 validación"], 3), d(r["Exhaustividad fallecido (umbral)"], 2), d(r["Precisión fallecido (umbral)"], 2), d(r["F2 fallecido (umbral)"], 3), d(r["F1 macro (umbral)"], 3), d(r["F2 fallecido (argmax)"], 3)] for c, r in tab_sel.iterrows()],
     "Fuente: Elaboración propia.", "umbral"),
    ("N", f"El modelo con mayor F2 de validación es {FINAL_TXT} ({d(UF['F2 validación'], 3)}), con un umbral de {d(UF['umbral'], 2)}. Los cinco candidatos con pesos de clase están muy próximos en validación (de {d(tab_sel[tab_sel.index.str.contains('pesos')]['F2 validación'].min(), 3)} a {d(tab_sel[tab_sel.index.str.contains('pesos')]['F2 validación'].max(), 3)}), por lo que la elección de uno u otro es sensible a la semilla y no debe leerse como una superioridad clara. En la prueba, el modelo final detecta el {pc(rec_f, 0)} de los siniestros mortales con una precisión de {d(pre_f, 2)}: de cada cinco alertas de siniestro mortal, aproximadamente una lo es. Su F2 es de {d(UF['F2 fallecido (umbral)'], 3)} y su F1 macro de {d(UF['F1 macro (umbral)'], 3)}. La regresión logística de referencia, sin tratamiento, detecta solo el {pc(base['Exhaustividad fallecido'], 0)}."),
    ("N", f"El umbral aporta menos de lo que cabría esperar cuando el modelo ya se entrena con pesos de clase. El F2 de {FINAL_TXT} con el umbral elegido ({d(UF['F2 fallecido (umbral)'], 3)}) es casi igual al que obtiene con la regla del argumento máximo ({d(UF['F2 fallecido (argmax)'], 3)}). La diferencia está en el punto de funcionamiento: el argumento máximo da una exhaustividad de {d(UF['Exhaustividad fallecido (argmax)'], 2)} con una precisión de {d(UF['Precisión fallecido (argmax)'], 2)} y un F1 macro de {d(UF['F1 macro (argmax)'], 3)}, y el umbral elegido da una exhaustividad de {d(rec_f, 2)} con una precisión de {d(pre_f, 2)} y un F1 macro de {d(UF['F1 macro (umbral)'], 3)}. Elegir el umbral con un criterio explícito convierte esa decisión en una elección consciente, en lugar de un efecto lateral de los pesos de clase. La Figura {{{{F:umbral}}}} muestra la curva de precisión-exhaustividad y cómo cambian las medidas con el umbral."),
    ("FIG", "Curva de precisión-exhaustividad de la clase «fallecido» y efecto del umbral en el modelo final (conjunto de prueba).", "umbral_fallecido.png", 15.5, "Fuente: Elaboración propia.", "umbral"),
    ("N", f"Con el modelo final, el conjunto de prueba de {n(SP['n_test'])} siniestros produce {n(ALERTAS)} alertas de siniestro mortal ({pc(ALERTAS / SP['n_test'])} de los siniestros), entre las que se encuentran {CMF[2][2]} de los {sum(CMF[2])} siniestros mortales reales. Es decir, para detectar algo más de la mitad de los siniestros mortales hay que revisar aproximadamente uno de cada {d(SP['n_test'] / ALERTAS, 0)} siniestros. La Tabla {{{{T:clases}}}} muestra el rendimiento por clase."),
    ("TABLE", "Rendimiento por clase del modelo final (conjunto de prueba, semilla 42).",
     ["Clase", "F1", "Exhaustividad", "Precisión"],
     [["Materiales", d(I["metricas_final_semilla42"]["F1 materiales"], 3), d(rec_cm[0], 3), d(prec_cm[0], 3)], ["Lesionados", d(I["metricas_final_semilla42"]["F1 lesionados"], 3), d(rec_cm[1], 3), d(prec_cm[1], 3)],
      ["Fallecido", d(I["metricas_final_semilla42"]["F1 fallecido"], 3), d(rec_cm[2], 3), d(I["metricas_final_semilla42"]["Precisión fallecido"], 3)]],
     "Fuente: Elaboración propia.", "clases"),
    ("N", f"La matriz de confusión del modelo final (Figura {{{{F:cm}}}}, semilla 42) muestra que acierta el {pc(rec_cm[0], 0)} de los siniestros con daños materiales, el {pc(rec_cm[1], 0)} de los de personas lesionadas y el {pc(rec_cm[2], 0)} de los de personas fallecidas, es decir, {CMF[2][2]} de {sum(CMF[2])}. De los siniestros mortales que no detecta, {CMF[2][1]} se clasifican como siniestros con lesionados y {CMF[2][0]} como de daños materiales."),
    ("FIG", "Matriz de confusión del modelo final (conjunto de prueba, semilla 42).", "matriz_confusion.png", 9.5, "Fuente: Elaboración propia.", "cm"),

    ("H2", "Pruebas estadísticas entre modelos de clasificación"),
    ("N", f"La Tabla {{{{T:pruebas}}}} recoge las comparaciones por pares con la semilla 42. Todas las diferencias entre el modelo final y la regresión logística de referencia son significativas: el modelo final detecta {n(p_fin_lr['ΔExhaustividad fallecido'] * N_TEST_F)} siniestros mortales más (diferencia de exhaustividad de {d(p_fin_lr['ΔExhaustividad fallecido'], 3)}, intervalo del 95 % {p_fin_lr['IC95 ΔExh.'].replace('.', ',')}) y su F1 macro es {d(p_fin_lr['ΔF1 macro'], 3)} puntos superior (intervalo {p_fin_lr['IC95 ΔF1'].replace('.', ',')}), con un valor de p de McNemar ajustado de {pmin(p_fin_lr['p Holm (fallecidos)'])} en los siniestros mortales. Se cumple, por tanto, el criterio de éxito del capítulo 4 frente a la referencia. Frente a los mismos algoritmos con la regla del argumento máximo, el modelo final tiene un F1 macro superior pero una exhaustividad menor: es un intercambio entre precisión y exhaustividad, no una mejora en todos los aspectos."),
    ("TABLE", "Comparaciones por pares entre modelos de clasificación (semilla 42).",
     ["A", "B", "ΔF1 macro (IC 95 %)", "ΔExhaustividad (IC 95 %)", "p Holm todas", "p Holm fallecidos"],
     [[r["A"], r["B"], f"{r['ΔF1 macro']:+.3f} {r['IC95 ΔF1']}".replace(".", ","), f"{r['ΔExhaustividad fallecido']:+.3f} {r['IC95 ΔExh.']}".replace(".", ","), pmin(r["p Holm (todas)"]), pmin(r["p Holm (fallecidos)"])] for _, r in PT.iterrows()],
     "Fuente: Elaboración propia. Δ = A menos B.", "pruebas"),
    ("N", f"Entre los algoritmos de aumento de gradiente afinados las diferencias son pequeñas. LightGBM y CatBoost con la regla del argumento máximo no se distinguen en la detección de los siniestros mortales (p ajustado = {pmin(PT[(PT['A'] == 'LightGBM afinado, argmax') & (PT['B'] == 'CatBoost afinado, argmax')].iloc[0]['p Holm (fallecidos)'])}), y LightGBM y XGBoost tampoco (p ajustado = {pmin(PT[(PT['A'] == 'LightGBM afinado, argmax') & (PT['B'] == 'XGBoost afinado, argmax')].iloc[0]['p Holm (fallecidos)'])}). Como el conjunto de prueba solo contiene {n(N_TEST_F)} siniestros mortales, estas pruebas tienen poca potencia y su resultado no significativo no demuestra que los modelos sean equivalentes."),

    ("H2", "Contraste de las explicaciones abiertas sobre el desbalance"),
    ("N", f"En la primera ronda de experimentos se observó que SMOTE no mejoraba los modelos de árboles y se atribuyó, sin comprobarlo, a que la interpolación entre indicadores binarios genera ejemplos poco realistas. Se contrastaron tres hechos. El primero es que el AP de la clase «fallecido», que no depende del umbral, es casi el mismo con las tres estrategias: para LightGBM es de {d(ap['LightGBM']['Sin tratamiento'], 3)} sin tratamiento, {d(ap['LightGBM']['Pesos de clase'], 3)} con pesos de clase y {d(ap['LightGBM']['SMOTE'], 3)} con SMOTE, y para XGBoost de {d(ap['XGBoost']['Sin tratamiento'], 3)}, {d(ap['XGBoost']['Pesos de clase'], 3)} y {d(ap['XGBoost']['SMOTE'], 3)}. Las estrategias no mejoran la capacidad del modelo para ordenar los siniestros según su riesgo; lo que cambian es el punto de corte con el que se decide."),
    ("N", f"El segundo hecho es que el modelo sin tratamiento, con un umbral adecuado, alcanza prácticamente lo que logran los pesos. LightGBM sin tratamiento y con el umbral elegido en validación obtiene un F2 de {d(SMI['lgbm_sin_trat_umbral']['F2 fallecido (umbral)'], 3)} y una exhaustividad de {d(SMI['lgbm_sin_trat_umbral']['Exhaustividad fallecido (umbral)'], 2)}, frente a un F2 de {d(UM.loc['LightGBM, pesos (afinado)', 'F2 fallecido (umbral)'], 3)} de LightGBM afinado con pesos de clase. Con la regla del argumento máximo, en cambio, el F2 del modelo sin tratamiento es de solo {d(SMI['lgbm_sin_trat_umbral']['F2 fallecido (argmax)'], 3)}. Este resultado concuerda con lo que describe la literatura: el sobremuestreo y los pesos equivalen, en esencia, a desplazar el umbral de decisión y no aportan información nueva (Elkan, 2001; Van den Goorbergh et al., 2022)."),
    ("N", f"El tercer hecho es que la variante que respeta las variables categóricas no mejora a la original. La Tabla {{{{T:smote}}}} compara, con LightGBM sobre variables ordinales con categorías nativas, la ausencia de tratamiento, los pesos de clase, la simple réplica de los casos minoritarios y SMOTE-NC (Chawla et al., 2002). SMOTE-NC es la variante con menor AP ({d(SMV.loc['SMOTE-NC', 'AP fallecido'], 3)}, frente a {d(SMV.loc['Sin tratamiento', 'AP fallecido'], 3)} sin tratamiento), de modo que generar ejemplos sintéticos empeora ligeramente la capacidad de ordenar, mientras que la réplica simple se comporta como los pesos de clase. La explicación original, que interpolar entre indicadores binarios genera ejemplos irreales, queda así matizada: el problema no es solo la codificación, ya que SMOTE-NC tampoco ayuda, sino que con estos datos los ejemplos sintéticos no añaden señal. Solo la regresión logística se beneficia con SMOTE respecto de no tratar, y ello se debe a que sin tratamiento su exhaustividad es casi nula, es decir, a un efecto del umbral."),
    ("TABLE", "Variantes de sobremuestreo con LightGBM sobre variables ordinales (conjunto de prueba, media ± desviación de cinco semillas).",
     ["Variante", "F1 macro", "Exhaust. fallecido", "Precisión fallecido", "AP fallecido"],
     [[v, pm(r["F1 macro"], r["F1 macro (sd)"]), d(r["Exhaustividad fallecido"], 2), d(r["Precisión fallecido"], 2), pm(r["AP fallecido"], r["AP fallecido (sd)"])] for v, r in SMV.iterrows()],
     "Fuente: Elaboración propia.", "smote"),

    ("H2", "Sensibilidad al periodo de estudio"),
    ("N", f"Para cuantificar el efecto de usar datos no consolidados se repitió el protocolo, con LightGBM con pesos de clase y los hiperparámetros por defecto, sobre toda la extracción hasta diciembre de 2026 ({n(SEN['n'])} siniestros). La partición cae en el {SEN['fecha_corte'][8:].lstrip('0')} de {mes_nombre[int(SEN['fecha_corte'][5:7])]} de {SEN['fecha_corte'][:4]}, y el conjunto de prueba tiene un {d(SEN['test_mat_pct'], 1)} % de siniestros de solo daños materiales frente al {d(SEN['train_mat_pct'], 1)} % del entrenamiento. El F1 macro es de {d(SEN['f1_macro'])}, {cal(SEN['f1_macro'], SEN['f1_macro_consol'])} al de {d(SEN['f1_macro_consol'])} del periodo consolidado, y el F1 de la clase de daños materiales es de {d(SEN['f1_materiales'])} frente a {d(SEN['f1_materiales_consol'])}. La exhaustividad de la clase «fallecido» pasa a {d(SEN['rec_fall'], 2)} y su precisión a {d(SEN['prec_fall'], 2)}. Las métricas del periodo completo no son comparables con las del periodo consolidado, porque el modelo se evalúa sobre una población distinta de la que se usó para entrenarlo, y confirman la decisión de cerrar el estudio en 2025."),

    ("H2", "Variables más influyentes"),
    ("N", f"La Figura {{{{F:shap}}}} muestra la importancia de las variables para la clase «fallecido» en {FINAL_TXT}, medida con la media del valor absoluto de SHAP en una muestra de 1 500 siniestros del conjunto de prueba. Las cinco variables con mayor contribución son: {top5}. Les siguen {', '.join(nice(k) for k in list(SH['top'])[5:8])}. Se trata de variables de la naturaleza del siniestro, del momento e iluminación, de la causa, del vehículo y de la completitud del registro. Estos valores indican la magnitud con que cada variable mueve la predicción del modelo, no su sentido ni una relación causal, y su contraste con la literatura se hace en el capítulo 6."),
    ("FIG", "Importancia de las variables para la clase «fallecido» (media del valor absoluto de SHAP).", "shap_fallecido.png", 13.5, "Fuente: Elaboración propia.", "shap"),

    ("H2", "Resultados del pronóstico mensual"),
    ("N", f"La Tabla {{{{T:pron}}}} recoge los errores medios de los {I['pron']['n_origenes']} orígenes y los 12 horizontes. Prophet obtiene el menor error: MAE de {d(PRON.loc['Prophet', 'MAE'], 1)} fallecidos al mes y MASE de {d(PRON.loc['Prophet', 'MASE'])}, un {pc(1 - rel['Prophet'], 0)} menos de error absoluto que el ingenuo estacional ({d(PRON.loc['Ingenuo estacional', 'MAE'], 1)}). Lo siguen SARIMA ({d(PRON.loc['SARIMA', 'MASE'])}) y el suavizado exponencial ({d(PRON.loc['Suavizado exponencial', 'MASE'])}). LightGBM con retardos tiene un MASE de {d(PRON.loc['LightGBM con retardos', 'MASE'])} y la red LSTM de {d(PRON.loc['LSTM', 'MASE'])}, ambos superiores a uno: no mejoran al pronóstico ingenuo estacional. Con un origen cada mes ({I['pron']['n_origenes_todos']} orígenes) el orden es el mismo y los MASE son {d(PRON85.loc['Prophet', 'MASE'])} (Prophet), {d(PRON85.loc['SARIMA', 'MASE'])} (SARIMA), {d(PRON85.loc['Suavizado exponencial', 'MASE'])} (suavizado exponencial) y {d(PRON85.loc['LSTM', 'MASE'])} (LSTM)."),
    ("TABLE", "Errores del pronóstico mensual con origen móvil (horizontes de 1 a 12 meses).",
     ["Modelo", "MAE", "RMSE", "MASE", "MASE (85 orígenes)"],
     [[k, d(r.MAE, 1), d(r.RMSE, 1), d(r.MASE), d(PRON85.loc[k, "MASE"])] for k, r in PRON.iterrows()],
     "Fuente: Elaboración propia. Las tres primeras columnas usan un origen cada seis meses; la última, un origen cada mes.", "pron"),
    ("N", f"La Tabla {{{{T:dm}}}} contrasta los modelos con la prueba de Diebold-Mariano sobre {I['pron']['n_origenes_todos']} orígenes mensuales. Prophet, SARIMA y el suavizado exponencial no se distinguen entre sí: la diferencia entre Prophet y SARIMA es de {d(dmr('Prophet', 'SARIMA')['Diferencia media de MAE (A-B)'], 2)} fallecidos al mes (p = {d(dmr('Prophet', 'SARIMA')['p DM'], 2)}) y entre Prophet y el suavizado exponencial de {d(dmr('Prophet', 'Suavizado exponencial')['Diferencia media de MAE (A-B)'], 2)} (p = {d(dmr('Prophet', 'Suavizado exponencial')['p DM'], 2)}). Sí mejoran al ingenuo estacional: SARIMA (p ajustado = {pmin(dmr('SARIMA', 'Ingenuo estacional')['p Holm'])}) y el suavizado exponencial (p ajustado = {pmin(dmr('Suavizado exponencial', 'Ingenuo estacional')['p Holm'])}). Prophet lo mejora con p = {pmin(dmr('Prophet', 'Ingenuo estacional')['p DM'])} sin corregir y {pmin(dmr('Prophet', 'Ingenuo estacional')['p Holm'])} tras la corrección de Holm. La red LSTM es peor que Prophet de forma significativa ({peq(dmr('LSTM', 'Prophet')['p Holm'])} tras la corrección de Holm) y no se distingue del ingenuo estacional. Por tanto, el criterio de éxito del capítulo 4 se cumple para SARIMA y el suavizado exponencial, y para Prophet solo sin corrección por comparaciones múltiples; no puede afirmarse que Prophet sea mejor que los otros dos."),
    ("TABLE", "Prueba de Diebold-Mariano entre modelos de pronóstico (85 orígenes mensuales).",
     ["Modelo A", "Modelo B", "Dif. media MAE (A-B)", "Estadístico DM", "p", "p Holm", "p Wilcoxon"],
     [[r["Modelo A"], r["Modelo B"], d(r["Diferencia media de MAE (A-B)"], 2), d(r["Estadístico DM"], 2), pmin(r["p DM"]), pmin(r["p Holm"]), pmin(r["p Wilcoxon"])] for _, r in DM.iterrows()],
     "Fuente: Elaboración propia. Una diferencia negativa indica que A comete menos error que B. Wilcoxon se incluye solo como referencia no paramétrica (no corrige el solapamiento entre orígenes).", "dm"),
    ("N", f"La Figura {{{{F:horiz}}}} muestra el MASE según el horizonte. No crece de forma regular con el horizonte: todos los modelos tienen picos en los horizontes 5 y 11 (MASE de Prophet de {d(MASEH.loc[5, 'Prophet'])} y {d(MASEH.loc[11, 'Prophet'])}). En el horizonte de un mes el mejor es el suavizado exponencial ({d(MASEH.loc[1, 'Suavizado exponencial'])}), mientras que Prophet tiene el menor MASE en {PROPH_H} de los doce horizontes, lo que explica su ventaja en el promedio."),
    ("FIG", "MASE de cada modelo de pronóstico según el horizonte.", "mase_horizonte.png", 13.5, "Fuente: Elaboración propia.", "horiz"),
    ("N", f"En la primera ronda de experimentos los picos de los horizontes 5 y 11 se atribuyeron, sin comprobarlo, a los meses afectados por la caída de 2020. Se contrastó en tres pasos. Primero, con orígenes en diciembre y en junio, los horizontes 5 y 11 corresponden a los meses de mayo y noviembre: desde diciembre, el horizonte 5 es mayo y el 11 es noviembre; desde junio, el 5 es noviembre y el 11 es mayo. La explicación es, por tanto, de calendario y no de horizonte. Segundo, al agrupar el error de los {I['pron']['n_origenes_todos']} orígenes por el mes que se pronostica (Figura {{{{F:mes}}}}), mayo es el mes con mayor error: el MASE medio de los tres mejores modelos es de {d(mase_mayo, 2)}, frente a {d(mase_resto, 2)} en el resto de los meses, y noviembre queda en {d(mase_mes.loc[11], 2)}."),
    ("FIG", "MASE de los tres mejores modelos según el mes del año que se pronostica.", "mase_mes_objetivo.png", 13.5, "Fuente: Elaboración propia.", "mes"),
    ("N", f"Tercero, al agrupar por el año del mes pronosticado (Figura {{{{F:anio}}}}), 2020 concentra el error: el MASE medio de los tres modelos es de {d(mase_2020, 2)} en 2020, frente a {d(mase_otros, 2)} en el promedio de los demás años. Ese año el nivel de la serie cayó por las restricciones de movilidad, y los modelos, que extrapolan el patrón de los años anteriores, no podían anticiparlo. Mayo de 2020 es además el mes de mayor error de todos ({d(PI['por_anio_5_11'].get('2020', {}).get('5', float('nan')), 2)}). Al excluir 2020, el MASE de mayo baja de {d(mase_mayo, 2)} a {d(mayo_s20, 2)} y el de noviembre queda en {d(nov_s20, 2)}, frente a {d(resto_s20, 2)} en los demás meses. Por tanto, la hipótesis inicial es en gran parte correcta: la mayor parte del pico se debe a 2020. Queda un efecto residual, más pequeño, en mayo y noviembre; en mayo contribuye también 2024 (MASE de {d(PI['por_anio_5_11'].get('2024', {}).get('5', float('nan')), 2)}), un año con un mes de mayo especialmente alto. La causa de ese efecto residual no puede determinarse con estos datos."),
    ("FIG", "MASE de los tres mejores modelos según el año del mes pronosticado.", "mase_anio_objetivo.png", 13, "Fuente: Elaboración propia.", "anio"),
    ("N", f"La Figura {{{{F:ultimo}}}} ilustra el pronóstico del último origen (diciembre de 2024) frente a lo ocurrido en 2025, con los cuatro modelos principales. Los modelos reproducen la estacionalidad anual y el nivel general, y fallan sobre todo en los meses de valores extremos, como era de esperar."),
    ("FIG", "Pronóstico de los doce meses de 2025 desde el origen de diciembre de 2024 frente a los valores observados.", "pronostico_ultimo_origen.png", 14, "Fuente: Elaboración propia.", "ultimo"),
]


# ------------------------------------------------------------------ capítulo 6
CH6 = [
    ("N", "Este capítulo interpreta los resultados del capítulo 5 frente a los objetivos del trabajo, a la literatura revisada y al uso previsto de los modelos. Se organiza en torno a las tres preguntas planteadas en el capítulo 1 y termina con las amenazas a la validez."),
    ("H2", "Qué algoritmo clasifica mejor la gravedad"),
    ("N", f"La respuesta depende del criterio con que se compare. Por F1 macro, que da el mismo peso a las tres clases, los algoritmos de aumento de gradiente y el bosque aleatorio con pesos de clase quedan en un rango estrecho (de {d(mejor_tab.iloc[2]['F1 macro'])} a {d(mejor_tab.iloc[0]['F1 macro'])} por defecto) y las diferencias entre ellos son del orden de la desviación entre semillas. Esto coincide con lo que describen las revisiones: los métodos de conjuntos de árboles superan de forma consistente a los modelos estadísticos, pero ningún método de este grupo domina de forma clara sobre los otros (Santos et al., 2022; Silva et al., 2020). Frente a la regresión logística de referencia, la ventaja es real en F1 macro (diferencia de {d(p_fin_lr['ΔF1 macro'], 3)} del modelo final, intervalo {p_fin_lr['IC95 ΔF1'].replace('.', ',')}) y muy marcada en la detección de los siniestros mortales."),
    ("N", f"Por el criterio del F2 de la clase «fallecido», que es el que corresponde al uso previsto, la comparación cambia de forma. La regresión logística con pesos de clase detecta una proporción alta de siniestros mortales ({d(clf('Regresión logística', 'Pesos de clase')['Exhaustividad fallecido'], 2)}), pero con una precisión de {d(clf('Regresión logística', 'Pesos de clase')['Precisión fallecido'], 2)}, y su AP ({d(clf('Regresión logística', 'Pesos de clase')['AP fallecido'], 2)}) es inferior al de los modelos de árboles (de {d(clf('LightGBM', 'Pesos de clase')['AP fallecido'], 2)} a {d(AJ['AP fallecido'].max(), 2)}, según el modelo y el ajuste). Es decir, no ordena mejor, solo corta más abajo. Los modelos de árboles con el umbral adecuado ofrecen mejores combinaciones de precisión y exhaustividad. Este resultado es coherente con la ventaja que se atribuye a los árboles sobre los datos tabulares con variables categóricas y valores ausentes (Grinsztajn et al., 2022), y con la conclusión de Parsa et al. (2020) sobre la competitividad de XGBoost con interpretación SHAP."),
    ("N", f"El perceptrón multicapa de scikit-learn tiene el peor rendimiento del conjunto (F1 macro de {d(clf('Perceptrón multicapa', 'Sin tratamiento')['F1 macro'])} sin tratamiento y {d(clf('Perceptrón multicapa', 'SMOTE')['F1 macro'])} con SMOTE) y es el único que no admite pesos de muestra. No puede concluirse que las redes neuronales sean inferiores en general, porque solo se probó una arquitectura pequeña y sin ajuste. Lo que sí se observa es que, con datos tabulares de este tamaño, los árboles son al menos tan buenos con un coste de ajuste menor."),
    ("N", "Hay que ser cautos al comparar las cifras con las de otros estudios. Los trabajos publicados difieren en el país, el periodo, la definición de las clases de gravedad, las variables disponibles y el protocolo de validación, y muchos usan particiones aleatorias que dan resultados más optimistas que la partición temporal de este trabajo (Santos et al., 2022; Silva et al., 2020). Por eso se compara el sentido de los resultados y no su valor absoluto. En el sentido, el trabajo confirma tres hallazgos de la literatura: que los métodos de conjuntos de árboles son competitivos o superiores a la regresión logística (Iranitalab y Khattak, 2017; Parsa et al., 2020), que el desbalance de clases condiciona la evaluación y obliga a mirar las métricas por clase (He y Garcia, 2009), y que la interpretación con SHAP es viable con modelos de árboles (Lundberg y Lee, 2017). Aporta además tres elementos que la literatura revisada suele omitir: la comprobación de la consolidación de los datos antes de evaluar, la separación explícita entre capacidad de ordenar y punto de corte, y las pruebas estadísticas entre modelos."),
    ("H2", "Qué priorizar: F1 macro o detección de siniestros mortales"),
    ("N", f"Falta decidir qué criterio manda para elegir el modelo. Se eligió el F2 de la clase «fallecido» porque el uso más plausible de un clasificador de gravedad con estos datos es de priorización: señalar los siniestros que merecen una atención más rápida. En ese uso, una alerta falsa tiene un coste de oportunidad, pero no detectar un siniestro mortal tiene un coste mayor. Con el criterio de F2, el modelo seleccionado ({FINAL_TXT}) detecta el {pc(rec_f, 0)} de los siniestros mortales con una precisión de {d(pre_f, 2)}. Eso significa que, por cada siniestro mortal detectado, hay unas {d((1 - pre_f) / pre_f, 1)} alertas falsas. Si el coste de revisar una alerta es bajo, el punto de funcionamiento es razonable; si fuera alto, bastaría subir el umbral, y la curva de la Figura {{{{F:umbral}}}} permite elegir otro punto. El modelo no sustituye al juicio de quien atiende el siniestro: el mejor resultado posible es mostrar una probabilidad, no una decisión automática."),
    ("N", "Es importante señalar lo que el umbral no hace. No mejora la capacidad del modelo para distinguir los siniestros mortales de los demás, que depende de las variables disponibles y se mide con el AP, que se mueve alrededor de 0,25 en todos los modelos de árboles. Un AP de 0,25 con una prevalencia de la clase de aproximadamente el 4 % es una mejora considerable sobre el azar, pero muestra que las circunstancias registradas en el lugar del siniestro explican solo una parte de por qué un siniestro es mortal. Variables como la velocidad de los vehículos, el uso de casco o cinturón, o la distancia a un centro de salud no están en el registro y probablemente aportarían más que un ajuste adicional del modelo."),
    ("H2", "Factores asociados a la gravedad"),
    ("N", f"Las variables con mayor contribución a la predicción de la clase «fallecido» en el modelo final son: {top5}. Entre las diez primeras predominan las circunstancias del hecho —naturaleza (colisión y atropello), causa (velocidad excesiva y no guardar la distancia de seguridad), momento e iluminación (hora y pleno día), tipo de vehículo y edad del responsable— junto con dos indicadores de ausencia en el registro (marca vial y tenencia de licencia sin dato). Esto es coherente con la literatura, que identifica la velocidad, la iluminación, el momento del día y la vulnerabilidad de los peatones como determinantes de la gravedad (Peden et al., 2004; Savolainen et al., 2011). Que el atropello y la causa de exceso de velocidad figuren entre las primeras es lo esperable, porque implican una mayor energía transferida a un cuerpo sin protección."),
    ("N", "Hay dos precauciones. La primera es que los valores SHAP miden cuánto mueve cada variable la predicción, no el sentido de ese efecto ni una relación causal; dos variables correlacionadas se reparten la importancia y los datos son observacionales (Molnar, 2022). En este trabajo solo se analiza la magnitud, y la dirección de cada efecto queda como trabajo futuro. La segunda es que la presencia de categorías «sin dato» entre las variables influyentes (marca vial y licencia) refleja patrones del proceso de registro más que factores físicos de riesgo; qué proceso lo explica no se ha investigado. No permiten decir que una intervención sobre una variable reduciría la mortalidad."),
    ("H2", "Qué modelo pronostica mejor la serie mensual"),
    ("N", f"En el pronóstico, Prophet tiene el menor error medio, pero la prueba de Diebold-Mariano muestra que su ventaja sobre SARIMA y el suavizado exponencial no es estadísticamente significativa, y que la ventaja sobre el ingenuo estacional solo sobrevive a la corrección por comparaciones múltiples en SARIMA y el suavizado exponencial. La lectura prudente es que, con una serie mensual de {SE['meses']} observaciones, los tres métodos estadísticos son equivalentes y mejoran de forma modesta (un {pc(1 - rel['SARIMA'], 0)} a un {pc(1 - rel['Prophet'], 0)} menos de error absoluto) a un pronóstico que repite el año anterior. Esto coincide con la evidencia de que los métodos estadísticos sencillos son muy competitivos frente a los de aprendizaje automático en series de esta longitud (Makridakis et al., 2018)."),
    ("N", f"La red LSTM tiene un MASE de {d(PRON.loc['LSTM', 'MASE'])}, no se distingue del ingenuo estacional y es peor que Prophet de forma significativa. Con entre 120 y 204 meses por origen se dispone de un centenar de ventanas de entrenamiento, una cantidad escasa para una red recurrente, de modo que el resultado es coherente con la advertencia de Hewamalage et al. (2021) de que estos modelos requieren más datos o un tratamiento específico para competir con los métodos clásicos. No se exploraron otras arquitecturas ni se afinó la red, por lo que el resultado vale para esta configuración y no descarta que el aprendizaje profundo pueda funcionar con otros diseños."),
    ("N", f"Los picos de error en los horizontes 5 y 11 se explican por el calendario: corresponden a los meses de mayo y noviembre. La hipótesis inicial, que los atribuía a la caída de 2020, resulta en gran parte correcta: 2020 concentra el error (MASE de {d(mase_2020, 2)} frente a {d(mase_otros, 2)} en los demás años) y, al excluirlo, el MASE de mayo baja de {d(mase_mayo, 2)} a {d(mayo_s20, 2)}. El efecto residual en mayo y noviembre es más pequeño y no se ha podido explicar. La consecuencia práctica es que los modelos, que extrapolan el comportamiento pasado, no anticipan cambios bruscos de nivel como el de 2020, y que un pronóstico mensual debe acompañarse de un intervalo, no solo de un valor puntual."),
    ("H2", "Implicaciones prácticas"),
    ("N", f"Para quien deba decidir si usar los modelos, conviene distinguir las dos tareas. El clasificador de gravedad es un apoyo a la priorización: con el umbral elegido, de cada {d(SP['n_test'] / ALERTAS, 0)} siniestros se señala aproximadamente uno, y esa selección contiene algo más de la mitad de los siniestros mortales ({pc(rec_cm[2], 0)} en la semilla 42; {pc(rec_f, 0)} de media en las cinco semillas). Lo que no puede hacer es identificar con seguridad un siniestro mortal, porque la mayoría de las alertas ({pc(1 - pre_f, 0)}) no lo son. El valor del modelo depende de que el coste de revisar una alerta sea bajo, por ejemplo si solo implica priorizar el orden de atención de casos que de todas formas se atienden."),
    ("N", "El pronóstico mensual, por su parte, mejora de forma modesta al pronóstico que repite el año anterior, y su principal utilidad es dar una referencia de lo esperable en cada mes. Sirve para detectar desviaciones: un mes con muchos más fallecidos que el pronóstico merece una revisión, mientras que uno dentro de lo esperado no aporta información nueva. No debe utilizarse para estimar el efecto de una medida de seguridad vial sin un diseño específico, porque el modelo no distingue entre un cambio de política y una fluctuación del nivel."),
    ("N", "Por último, el estudio muestra que la calidad del registro condiciona cualquier modelo. El cambio de composición de los datos de 2026 habría invalidado una evaluación hecha sin comprobar la consolidación, y es un riesgo permanente para un clasificador que se actualice con datos nuevos. Se recomienda vigilar la composición de las clases del registro como una medida de control antes de reentrenar."),
    ("H2", "Contraste con los objetivos específicos"),
    ("N", "La Tabla {{T:obj}} resume el grado de consecución de cada uno de los objetivos específicos planteados en el capítulo 3."),
    ("TABLE", "Grado de consecución de los objetivos específicos.",
     ["Objetivo específico", "Resultado", "Estado"],
     [["Analizar la literatura sobre predicción de gravedad y pronóstico de siniestros", f"Capítulo 2: seis bloques temáticos ({len(b1.REFERENCES) + 15} referencias en la memoria)", "Cumplido"],
      ["Describir y depurar la base de datos", f"Apartado 5.1: ausentes, anonimización y análisis de consolidación que llevó a cerrar el periodo en 2025", "Cumplido"],
      ["Comparar al menos cinco algoritmos de clasificación con distintas estrategias frente al desbalance", f"Seis algoritmos × tres estrategias con {NSEM} semillas, ajuste de hiperparámetros y umbral", "Cumplido"],
      ["Comparar al menos cuatro modelos de pronóstico con origen móvil", "Seis modelos (incluida la LSTM), 15 y 85 orígenes y prueba de Diebold-Mariano", "Cumplido"],
      ["Identificar las variables más influyentes con SHAP y contrastarlas con la literatura", "Apartado 5.8 y apartado 6.3", "Cumplido, con la salvedad de que SHAP no indica causalidad"],
      ["Establecer recomendaciones sobre el uso de los modelos y sobre la mejora del registro", "Apartados 6.2, 6.5 y 7.2", "Cumplido"]],
     "Fuente: Elaboración propia.", "obj"),
    ("N", f"El objetivo general planteaba que el mejor clasificador superara a la regresión logística de referencia con una diferencia estadísticamente significativa al nivel del cinco por ciento, y que el mejor modelo de pronóstico alcanzara un MASE inferior a uno. El primer criterio se cumple: la diferencia con la referencia es significativa en F1 macro y en la detección de siniestros mortales. El segundo se cumple en el valor puntual de Prophet ({d(PRON.loc['Prophet', 'MASE'])}, con {d(PRON85.loc['Prophet', 'MASE'])} con origen mensual), aunque la mejora sobre el ingenuo estacional con significación estadística solo se demuestra para SARIMA y el suavizado exponencial."),
    ("H2", "Amenazas a la validez"),
    ("L", "Validez de los datos. Los registros de 2026 no están consolidados, y aunque el periodo de estudio se cerró en 2025, la causa del cambio de composición no está confirmada por el ONASEVI. Los datos de personas fallecidas del registro de siniestros subestiman los fallecimientos posteriores a la inspección policial, lo que afecta a la variable objetivo."),
    ("L", f"Validez estadística. El conjunto de prueba tiene {n(N_TEST_F)} siniestros mortales, de modo que las medidas de la clase «fallecido» tienen intervalos amplios. Con cinco semillas se cuantifica la variabilidad del entrenamiento, pero no la del periodo de prueba, que es único. En el pronóstico, los orígenes son consecutivos y se solapan; la prueba de Diebold-Mariano lo tiene en cuenta con la varianza de largo plazo, pero la potencia es limitada."),
    ("L", "Validez de la selección. El modelo final se eligió con una regla fijada de antemano (F2 en la validación interna). Los cinco candidatos con pesos de clase están muy próximos, de modo que otra semilla podría haber elegido otro; la conclusión no es que ese algoritmo sea el mejor, sino que el procedimiento produce un modelo con las propiedades descritas."),
    ("L", "Validez externa. Los resultados se refieren a El Salvador y a los dos años del registro de siniestros. No se han evaluado en otros países ni en periodos posteriores, y el modelo puede degradarse si cambia el criterio de registro, como ocurrió en 2026."),
    ("L", "Validez de construcción. Las variables se limitan a las conocidas en el lugar del siniestro, lo que es correcto para evitar fugas de información, pero deja fuera factores que la literatura considera determinantes, como la velocidad."),
]

# ------------------------------------------------------------------ capítulo 7
CH7_CONC = [
    ("N", f"El trabajo ha comparado modelos de aprendizaje automático y estadísticos en dos tareas de predicción de la siniestralidad vial de El Salvador con datos del ONASEVI: la clasificación de la gravedad de {n(NV)} siniestros de 2024 y 2025 y el pronóstico de la serie mensual de personas fallecidas de 2008 a 2025. Las conclusiones principales son las siguientes."),
    ("L", f"El periodo de estudio debe limitarse a los datos consolidados. Los registros de 2026 tienen una proporción de siniestros de solo daños materiales muy inferior a la de los veinticuatro meses anteriores (del {d(C['mat_pct_2024_25'], 0)} % a menos del 20 %) y la caída coincide con el paso de los registros migrados a los ingresados de forma directa. Usarlos distorsiona la evaluación (apartado 5.7)."),
    ("L", f"Los modelos de aumento de gradiente y el bosque aleatorio superan a la regresión logística de referencia en la clasificación de la gravedad, con una diferencia significativa. Entre ellos las diferencias son pequeñas y del orden de la variabilidad entre semillas."),
    ("L", f"Para la detección de siniestros mortales, el criterio que se propone es el F2 de la clase «fallecido», con el umbral elegido en validación. El modelo final ({FINAL_TXT}) detecta el {pc(rec_f, 0)} de los siniestros mortales con una precisión de {d(pre_f, 2)}, frente al {pc(base['Exhaustividad fallecido'], 0)} de la referencia."),
    ("L", "Los pesos de clase, el sobremuestreo y el ajuste del umbral actúan sobre el punto de corte y no sobre la capacidad de ordenar los siniestros por riesgo. SMOTE no mejora a los árboles y su variante para variables categóricas tampoco."),
    ("L", f"El ajuste de hiperparámetros no mejoró el F1 macro en la prueba de forma general, lo que indica que la variabilidad temporal de los datos pesa más que el ajuste fino."),
    ("L", "En el pronóstico, Prophet, SARIMA y el suavizado exponencial mejoran de forma modesta al pronóstico ingenuo estacional y no se distinguen entre sí. La red LSTM no mejora al ingenuo. El error se concentra en 2020 y, en menor medida, en los meses de mayo y noviembre."),
    ("L", "Las variables sobre la naturaleza del siniestro (colisión y atropello), el momento y la iluminación (hora y pleno día), la causa (velocidad excesiva y distancia de seguridad) y el vehículo son las de mayor contribución a la predicción de siniestros mortales, de acuerdo con la literatura, aunque sin interpretación causal."),
    ("N", "En cuanto a los objetivos, los seis objetivos específicos se han cumplido y se cumple el objetivo general en lo que se refiere a la regresión logística de referencia y, con la salvedad de la significación estadística indicada en el capítulo 6, al error del pronóstico."),
    ("N", f"Respecto a las tres preguntas del planteamiento, la primera, sobre qué algoritmo de clasificación ofrece el mejor desempeño, se responde así: los métodos de aumento de gradiente y el bosque aleatorio con pesos de clase superan de forma significativa a la regresión logística de referencia, sin que haya una diferencia clara entre ellos. La segunda, sobre el modelo de pronóstico con menor error, se responde con Prophet por el valor puntual, aunque no se distingue estadísticamente de SARIMA ni del suavizado exponencial. La tercera, sobre las variables con mayor contribución, se responde con la naturaleza del siniestro, la hora y la iluminación, la causa (velocidad y distancia de seguridad) y el tipo de vehículo."),
    ("H2", "Recomendaciones y limitaciones"),
    ("N", "Para quienes gestionan el registro, la recomendación principal es documentar el cambio del registro de febrero de 2026 y garantizar que los siniestros de solo daños materiales se registren con el mismo criterio que antes. Mientras no se aclare, los datos de 2026 no deberían usarse para entrenar ni evaluar modelos. Para quienes pretendan usar un clasificador de gravedad, se recomienda usarlo como herramienta de priorización con probabilidades, fijar el umbral con el criterio explícito del coste de las alertas y revisar el modelo cuando cambie el registro."),
    ("N", "Las limitaciones principales son las descritas en las amenazas a la validez: el pequeño número de siniestros mortales en la prueba, la causa del cambio de 2026 sin confirmar, la ausencia de variables como la velocidad y el uso de una única configuración de red LSTM."),
]

CH7_FUT = [
    ("L", "Confirmar con el ONASEVI la causa del cambio de composición de 2026 y, cuando los datos estén consolidados, reevaluar los modelos con un periodo de prueba posterior."),
    ("L", "Incorporar variables que hoy no están en el registro, como la velocidad estimada, el uso de casco y cinturón o la distancia a los centros de atención, y datos externos como el calendario de festivos y la meteorología."),
    ("L", "Evaluar la calibración de las probabilidades y calibrarlas (por ejemplo, con regresión isotónica) antes de usar el modelo para priorizar."),
    ("L", "Explorar arquitecturas de aprendizaje profundo para datos tabulares y para series cortas, y modelos jerárquicos que aprovechen la serie por departamento."),
    ("L", "Pronosticar las muertes con mayor resolución temporal, por ejemplo diaria o semanal. El trabajo solo pronostica el total mensual del país, y con unas 66 personas fallecidas al mes de media en 2025 una serie diaria tendría muy pocos casos y mucho ruido, por lo que habría que comprobar si un modelo la puede predecir con fiabilidad."),
    ("L", "Incorporar la dimensión geográfica para estimar en qué zonas o tramos es más probable que ocurran los siniestros graves, por ejemplo agrupando los siniestros por departamento, municipio o tramo vial. El trabajo actual clasifica la gravedad de siniestros ya ocurridos y pronostica totales nacionales, y no predice dónde ocurrirán."),
    ("L", "Estudiar el efecto de las medidas de seguridad vial con modelos causales o de intervención sobre la serie."),
    ("L", "Evaluar la utilidad del modelo con las personas que deben atender los siniestros, midiendo el coste real de las alertas falsas."),
]

# ------------------------------------------------------------------ anexos
VARS = [("Naturaleza_Accidente", "Tipo de siniestro (colisión, atropello, vuelco, etc.)"), ("Causa_Accidente", "Causa atribuida por la policía"), ("Departamento, Municipio", "Ubicación administrativa"),
        ("Tipo_Superficie", "Estado de la superficie de la vía"), ("Caracteristica_Via", "Categoría de la vía"), ("Tipo_Calzada", "Sentidos de circulación"), ("Tipo_Tramo", "Trazado del tramo"),
        ("Tipo_Interseccion", "Tipo de intersección"), ("Tipo_Circulacion", "Fluidez del tránsito"), ("Tipo_Visibilidad", "Visibilidad"), ("Tipo_Luminosidad", "Iluminación"),
        ("Prioridad_Paso", "Señalización de la prioridad de paso"), ("Marca_Vial", "Marca vial o ruta"), ("Factor_Atmosferico", "Condición atmosférica"), ("Tipo_de_Maniobra", "Maniobra del responsable"),
        ("Clase_Vehiculo_Responsable", "Clase del vehículo responsable"), ("Genero_Responsable", "Género del responsable"), ("Responsable_Porta_Licencia", "Si se registró licencia (sí/no)"),
        ("hora, mes, dia_semana, fin_semana", "Derivadas de la fecha y la hora del siniestro"), ("edad_resp, antig_veh", "Edad del responsable y antigüedad del vehículo"), ("alcohol, alcohol_pos", "Grados de alcohol y si es positivo")]
ANNEX = [
    ("N", "El código fuente de los experimentos (extracción y anonimización de los datos, cuaderno de experimentos y generación de este documento) no se mantiene de forma permanente en un repositorio público porque la institución que autoriza el uso de los datos, el ONASEVI, no permite su difusión en plataformas abiertas. El autor es el único autor y propietario del código. Con la conformidad del director, el código se pondrá en un repositorio público únicamente durante el periodo de revisión del trabajo, y después pasará a ser privado. El repositorio está en https://github.com/Rosalioalfre2/tfm-siniestralidad-vial-el-salvador e incluye el código y los datos anonimizados."),
    ("N", "Los datos pueden difundirse en su versión anonimizada, sin nombres, números de documentos de identidad ni otros campos que permitan identificar a las personas involucradas. La extracción del 5 de diciembre de 2026 conserva el identificador de la inspección como un código irreversible y sustituye el número de licencia por un indicador de si se registró."),
    ("AX", "Declaración de uso de inteligencia artificial"),
    ("N", "En cumplimiento de las indicaciones de la Universidad Internacional de La Rioja sobre el uso ético de la inteligencia artificial, se declara que en la elaboración de este trabajo se han utilizado los asistentes Claude (Anthropic, 2026) y ChatGPT (OpenAI, 2026) como apoyo en la búsqueda de bibliografía, la estructura de los capítulos, la escritura del código de los experimentos y la redacción del texto. El autor ha revisado el contenido y el código, ha extraído y analizado los datos, y ha tomado las decisiones sobre el tema, los objetivos, la metodología y la interpretación de los resultados. Las cifras del documento proceden de las salidas del cuaderno de experimentos. El autor asume la responsabilidad completa sobre el documento."),
    ("AX", "Resultados complementarios"),
    ("N", "La Tabla {{T:hpsel}} recoge los hiperparámetros seleccionados por la búsqueda con validación cruzada temporal. La Tabla {{T:mase_mes}} detalla el MASE medio por mes del año que se pronostica para los tres mejores modelos."),
    ("TABLE", "Hiperparámetros seleccionados.", ["Modelo", "Hiperparámetros"],
     [[m, ", ".join(f"{k} = {v}" for k, v in json.loads(r["Mejores hiperparámetros"]).items())] for m, r in HP.iterrows()], "Fuente: Elaboración propia.", "hpsel"),
    ("TABLE", "MASE por mes del año que se pronostica (85 orígenes mensuales).", ["Mes", "Prophet", "SARIMA", "Suavizado exponencial"],
     [[mes_nombre[int(k)].capitalize()] + [d(v, 2) for v in r.values] for k, r in MESOBJ.iterrows()], "Fuente: Elaboración propia.", "mase_mes"),
    ("AX", "Variables predictoras"),
    ("N", "La Tabla {{T:vars}} describe las variables usadas en la clasificación de la gravedad."),
    ("TABLE", "Variables predictoras de la clasificación.", ["Variable", "Descripción"], [list(v) for v in VARS], "Fuente: Elaboración propia a partir de la base de datos del ONASEVI.", "vars"),
    ("H1U", "Índice de acrónimos"),
    ("ACR", "AP", "Precisión media (*Average Precision*), área bajo la curva de precisión-exhaustividad."),
    ("ACR", "ARIMA / SARIMA", "Modelo autorregresivo integrado de media móvil / con componente estacional."),
    ("ACR", "CRISP-DM", "Proceso estándar entre industrias para la minería de datos (*Cross-Industry Standard Process for Data Mining*)."),
    ("ACR", "DM", "Prueba de precisión predictiva de Diebold-Mariano."),
    ("ACR", "F1 / F2", "Media armónica de precisión y exhaustividad (equilibrada en F1; con doble peso a la exhaustividad en F2)."),
    ("ACR", "LSTM", "Red neuronal recurrente de memoria a corto y largo plazo (*Long Short-Term Memory*)."),
    ("ACR", "MAE", "Error absoluto medio (*Mean Absolute Error*)."),
    ("ACR", "MASE", "Error absoluto escalado medio (*Mean Absolute Scaled Error*)."),
    ("ACR", "ONASEVI", "Observatorio Nacional de Seguridad Vial de El Salvador."),
    ("ACR", "PNC", "Policía Nacional Civil de El Salvador."),
    ("ACR", "RMSE", "Raíz del error cuadrático medio (*Root Mean Squared Error*)."),
    ("ACR", "ROC", "Característica operativa del receptor (*Receiver Operating Characteristic*)."),
    ("ACR", "SHAP", "Explicaciones aditivas de Shapley (*SHapley Additive exPlanations*)."),
    ("ACR", "SMOTE / SMOTE-NC", "Técnica de sobremuestreo sintético de la clase minoritaria / variante para variables nominales y continuas."),
    ("ACR", "TFE / TFM", "Trabajo Fin de Estudios / Trabajo Fin de Máster."),
    ("ACR", "VMT", "Viceministerio de Transporte de El Salvador."),
    ("ACR", "WHO", "Organización Mundial de la Salud (*World Health Organization*)."),
]

EXTRA_REFS = [
    "Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281-305.",
    "Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation, 10*(7), 1895-1923. https://doi.org/10.1162/089976698300017197",
    "Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics, 13*(3), 253-263. https://doi.org/10.1080/07350015.1995.10524599",
    "Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics, 7*(1), 1-26. https://doi.org/10.1214/aos/1176344552",
    "Elkan, C. (2001). The foundations of cost-sensitive learning. En *Proceedings of the 17th International Joint Conference on Artificial Intelligence* (pp. 973-978). Morgan Kaufmann.",
    "Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? En *Advances in Neural Information Processing Systems 35* (Datasets and Benchmarks Track).",
    "Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting, 13*(2), 281-291. https://doi.org/10.1016/S0169-2070(96)00719-4",
    "Hewamalage, H., Bergmeir, C., & Bandara, K. (2021). Recurrent neural networks for time series forecasting: Current status and future directions. *International Journal of Forecasting, 37*(1), 388-427. https://doi.org/10.1016/j.ijforecast.2020.06.008",
    "Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65-70.",
    "Lipton, Z. C., Elkan, C., & Naryanaswamy, B. (2014). Optimal thresholding of classifiers to maximize F1 measure. En *Machine Learning and Knowledge Discovery in Databases* (pp. 225-239). Springer. https://doi.org/10.1007/978-3-662-44851-9_15",
    "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153-157. https://doi.org/10.1007/BF02295996",
    "Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica, 55*(3), 703-708. https://doi.org/10.2307/1913610",
    "Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432",
    "Van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association, 29*(9), 1525-1534. https://doi.org/10.1093/jamia/ocac093",
    "Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin, 1*(6), 80-83. https://doi.org/10.2307/3001968",
]


def referencias():
    key = lambda s: re.sub(r"[^a-záéíóúñ ]", "", s.lower())
    return sorted(b1.REFERENCES + EXTRA_REFS, key=key)


# ------------------------------------------------------------------ construcción
def numerar(secuencias):
    """Asigna números de tabla y figura en el orden de aparición y devuelve {clave: texto}."""
    nt, nf, ref = 3, 0, {}
    for items in secuencias:
        for it in items:
            if it[0] == "TABLE":
                nt += 1
                ref["T:" + it[5]] = str(nt)
            elif it[0] == "FIG":
                nf += 1
                ref["F:" + it[5]] = str(nf)
    return ref


def resolver(items, ref):
    out = []
    for it in items:
        if it[0] in ("N", "L", "H2", "H3", "AX") and "{{" in it[1]:
            txt = re.sub(r"\{\{([TF]:\w+)\}\}", lambda m: ref[m.group(1)], it[1])
            it = (it[0], txt)
        out.append(it)
    return out


def build():
    aplicar_fix()
    chapters = [CH4, CH5, CH6, CH7_CONC, CH7_FUT, ANNEX]
    ref = numerar(chapters)
    CH4r, CH5r, CH6r, CH7cr, CH7fr, ANNEXr = (resolver(c, ref) for c in chapters)

    doc = docx.Document(str(b1.TEMPLATE))
    doc.core_properties.author = b1.AUTHOR
    doc.core_properties.title = b1.TITLE
    P = list(doc.paragraphs)
    bullet_ppr = copy.deepcopy(P[82]._p.pPr)

    def picture(par, name, width):
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.add_run().add_picture(str(HERE / "figuras" / name), width=Cm(width))

    def insert(anchor, items):
        for item in items:
            kind = item[0]
            if kind == "TABLE":
                caption, header, rows, source = item[1:5]
                cap = anchor.insert_paragraph_before(style="Caption")
                cap.paragraph_format.keep_with_next = True
                cap.add_run("Tabla ").bold = True
                b1.seq_field(cap, "Tabla")
                cap.add_run(". ")
                cap.add_run(caption).italic = True
                table = doc.add_table(rows=1 + len(rows), cols=len(header))
                b1.set_cell_borders(table)
                for ri, row in enumerate([header] + rows):
                    for ci, value in enumerate(row):
                        cp = table.cell(ri, ci).paragraphs[0]
                        cp.style = doc.styles["No Spacing"]
                        run = cp.add_run(value)
                        run.font.size = Pt(8 if len(header) > 6 else 9 if len(header) > 4 else 10)
                        run.bold = ri == 0
                anchor._p.addprevious(table._tbl)
                anchor.insert_paragraph_before(source, style="Pie de foto-tabla")
                continue
            if kind == "FIG":
                caption, name, width, source = item[1:5]
                cap = anchor.insert_paragraph_before(style="Caption")
                cap.paragraph_format.keep_with_next = True
                cap.add_run("Figura ").bold = True
                b1.seq_field(cap, "Figura")
                cap.add_run(". ")
                cap.add_run(caption).italic = True
                pic = anchor.insert_paragraph_before(style="Pie de foto-tabla")
                pic.paragraph_format.keep_with_next = True
                picture(pic, name, width)
                anchor.insert_paragraph_before(source, style="Pie de foto-tabla")
                continue
            if kind == "ACR":
                par = anchor.insert_paragraph_before(style="List Paragraph")
                par._p.remove(par._p.pPr)
                par._p.insert(0, copy.deepcopy(bullet_ppr))
                par.add_run(item[1]).bold = True
                par.add_run(": ")
                b1.add_runs(par, item[2])
                continue
            style = {"N": "Normal", "H1": "Heading 1", "H1U": "Título 1 sin numerar", "H2": "Heading 2", "H3": "Heading 3", "L": "List Paragraph", "AX": "Anexo"}[kind]
            par = anchor.insert_paragraph_before(style=style)
            if kind == "L":
                par._p.remove(par._p.pPr)
                par._p.insert(0, copy.deepcopy(bullet_ppr))
            b1.add_runs(par, item[1])

    def replace_block(first, last, anchor_idx, items):
        for idx in range(first, last + 1):
            b1.remove(P[idx])
        insert(P[anchor_idx], items)

    # Portada y cabecera
    for par in P[:15]:
        for run in par.runs:
            if "Inteligencia artificial" in run.text:
                run.text = run.text.replace("Inteligencia artificial", "Inteligencia Artificial")
    P[10].runs[0].text = b1.TITLE
    for run in P[10].runs[1:]:
        run.text = ""
    for row, value in zip(doc.tables[0].rows, [b1.AUTHOR, "Comparativa de soluciones", "Miguel Ángel Navarro Arenas", FECHA_ENTREGA]):
        row.cells[1].paragraphs[0].add_run(value)
    for section in doc.sections:
        # La página queda en A4, como pide la plantilla. Se mantiene la separación de la cabecera que sugirió el director.
        section.header_distance = Cm(0.8)
        section.top_margin = Cm(3.2)
        for header in (section.header, section.first_page_header):
            for par in header.paragraphs:
                for old, new in (("Nombre y apellidos del estudiante", b1.AUTHOR), ("Título del Trabajo Fin de Estudios", b1.TITLE)):
                    if par.text.strip() == old:
                        par.runs[0].text = new
                        for run in par.runs[1:]:
                            run.text = ""

    replace_block(16, 21, 22, FRONT_RESUMEN)
    replace_block(26, 28, 29, FRONT_ABSTRACT)
    replace_block(73, 77, 78, b1.CH1_INTRO)
    replace_block(79, 99, 100, b1.CH1_MOTIVACION)
    replace_block(101, 106, 107, b1.CH1_PLANTEAMIENTO)
    replace_block(108, 108, 109, CH1_ESTRUCTURA)
    replace_block(112, 117, 118, b1.CH2_INTRO)
    insert(P[119], b1.CH2_CONTEXTO)
    replace_block(120, 120, 121, b1.CH2_ESTADO)
    replace_block(122, 122, 123, b1.CH2_CONCLUSIONES)
    replace_block(126, 132, 133, b1.CH3_INTRO)
    replace_block(134, 136, 137, b1.CH3_GENERAL)
    replace_block(138, 163, 164, b1.CH3_ESPECIFICOS_INTRO + b1.CH3_ESPECIFICOS)
    replace_block(165, 165, 166, b1.CH3_METODO)

    # Capítulos 4 a 6. El párrafo 167 de la plantilla es el título del capítulo 4.
    h4 = P[167]
    h4.style = doc.styles["Heading 1"]
    h4.runs[0].text = "Planteamiento de la comparativa"
    for run in h4.runs[1:]:
        run.text = ""
    for idx in range(168, 226):
        b1.remove(P[idx])
    insert(P[226], CH4r)
    insert(P[226], [("H1", "Desarrollo de la comparativa")] + CH5r)
    insert(P[226], [("H1", "Discusión y análisis de resultados")] + CH6r)

    replace_block(228, 230, 231, CH7cr)
    replace_block(232, 232, 233, CH7fr)
    # el capítulo 7 de la plantilla trae dos subtítulos (conclusiones y trabajo futuro): se quitan los de la plantilla
    for idx in range(238, 242):
        b1.remove(P[idx])
    bib_ppr = copy.deepcopy(P[242]._p.pPr)
    for rf in referencias():
        par = P[243].insert_paragraph_before(style="Bibliography")
        if bib_ppr is not None:
            if par._p.pPr is not None:
                par._p.remove(par._p.pPr)
            par._p.insert(0, copy.deepcopy(bib_ppr))
        b1.add_runs(par, rf)
    b1.remove(P[242])
    replace_block(245, 247, 248, ANNEXr)

    # Relleno vacío del índice en la plantilla: con índices largos desborda y deja una página en blanco antes del capítulo 1
    allp = doc.paragraphs
    first = next(k for k, q in enumerate(allp) if q.style.name == "Heading 1")
    k = first - 2   # first-1 lleva el salto de sección y se conserva
    while allp[k].style.name == "Título Índices" and not any(x in allp[k]._p.xml for x in ("<w:r>", "<w:r ", "w:fldChar", "w:sectPr", "w:bookmark", "w:fldSimple")):
        b1.remove(allp[k]); k -= 1
    for q in list(doc.paragraphs):   # sin justificar: las URL largas abrían huecos enormes entre palabras
        if q.style.name == "Heading 4" and not q.text.strip():
            b1.remove(q)
            continue
        if q.style.name in ("Bibliography", "Anexo"):
            q.alignment = WD_ALIGN_PARAGRAPH.LEFT
        # Normativa UNIR: cada capítulo (Heading 1), anexo y sección final sin numerar comienza en una nueva página.
        if q.style.name in ("Heading 1", "Anexo", "Título 1 sin numerar") and q.text.strip() and q is not allp[first]:   # el primer capítulo ya va tras un salto de sección
            q.paragraph_format.page_break_before = True
        # Consistencia de mayúsculas/minúsculas en todos los títulos (igual que capítulos 1-3)
        if q.style.name in ("Heading 1", "Heading 2"):
            for run in q.runs:
                run.font.all_caps = False
        # Limpiar espacios iniciales heredados de la plantilla en encabezados del capítulo 7
        if q.style.name == "Heading 2" and q.runs and q.runs[0].text.startswith(" "):
            q.runs[0].text = q.runs[0].text.lstrip()

    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    doc.settings.element.append(update)
    doc.save(str(OUT))
    print("guardado", OUT)


if __name__ == "__main__":
    build()
