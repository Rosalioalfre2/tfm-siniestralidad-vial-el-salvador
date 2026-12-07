"""Extrae y anonimiza los datos del ONASEVI (requiere VPN). La clave se lee de appsettings.json de ApiSiniestros; no se guarda en este repositorio.
Uso: python extraer_datos.py [carpeta_salida]"""
import hashlib, json, os, re, sys
from pathlib import Path
import pandas as pd, pymssql

SAL = Path(sys.argv[1] if len(sys.argv) > 1 else "datos"); SAL.mkdir(exist_ok=True)
cfg_path = os.environ["ONASEVI_APPSETTINGS"]
cs = json.load(open(cfg_path))["ConnectionStrings"]["DB_DATOS_PNC_MANUALES"]
kv = dict(p.split("=", 1) for p in cs.split(";") if "=" in p)
cn = pymssql.connect(
    server=os.environ["ONASEVI_DB_HOST"],
    port=int(os.environ.get("ONASEVI_DB_PORT", "1433")),
    user=kv["User Id"],
    password=kv["Password"],
    database=kv.get("Initial Catalog", kv.get("Database", "DB_DATOS_PNC_MANUALES")),
    login_timeout=30,
)
q = lambda sql: pd.read_sql(sql, cn)
h = lambda v: hashlib.sha256(f"onasevi-tfm|{v}".encode()).hexdigest()[:12]

s = q("""SELECT [Id_Inspección] id_inspeccion, Fecha_Accidente, Hora_Accidente, Naturaleza_Accidente, Causa_Accidente, Tipo_Daño,
 Departamento, Distrito, Municipio, Tipo_Superficie, Caracteristica_Via, Tipo_Calzada, Tipo_Tramo, [Tipo_Intersección] Tipo_Interseccion,
 [Tipo_Circulación] Tipo_Circulacion, Tipo_Visibilidad, Tipo_Luminosidad, Prioridad_Paso, Marca_Vial, Factor_Atmosferico, Tipo_de_Maniobra,
 [Clase_Vehículo_Responsable] Clase_Vehiculo_Responsable, [Año_Vehículo_Responsable] Anio_Vehiculo_Responsable, Genero_Responsable,
 Edad_Responsable, Responsable_Detenido, Grados_Alcohol, Responsable_Porta_Licencia, tipo_registro, created_at
 FROM Siniestros WHERE deleted_at IS NULL""")
s["id_inspeccion"] = s.id_inspeccion.map(h)
# el original trae números de licencia: se guarda solo SI (hay un número distinto de cero) o NO
lic = lambda v: None if pd.isna(v) else ("SI" if re.search(r"[1-9]", str(v)) else "NO")
s["Responsable_Porta_Licencia"] = s.Responsable_Porta_Licencia.map(lic)
s["Fecha_Accidente"] = pd.to_datetime(s.Fecha_Accidente).dt.date
s.to_csv(SAL / "siniestros.csv", index=False)

p = q("""SELECT [Id Inspección] id_inspeccion, Sexo, Edad, Resultado, Calidad, [Clase Vehículo] Clase_Vehiculo, [Fecha Accidente] Fecha_Accidente,
 Efecto, Cinturon, [Tipo Lesión] Tipo_Lesion FROM Personas WHERE deleted_at IS NULL""")
p["id_inspeccion"] = p.id_inspeccion.map(h); p.to_csv(SAL / "personas.csv", index=False)

f = q("SELECT Anio, Mes, FechaAccidente, FechaMuerte, Departamento, Sexo, Edad FROM FallecidosManual WHERE deleted_at IS NULL")
f.to_csv(SAL / "fallecidos.csv", index=False)
print(len(s), len(p), len(f), s.Fecha_Accidente.min(), s.Fecha_Accidente.max())
