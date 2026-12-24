# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "synapse_pyspark"
# META   },
# META   "dependencies": {
# META     "lakehouse": {
# META       "default_lakehouse_name": "lh_terremotos"
# META     }
# META   }
# META }

# MARKDOWN ********************

# # Bronze
#
# Busca no USGS tudo que mudou desde a última carga (marca d'água = maior `updated` da silver, menos 1 hora)
# e grava a resposta inteira num arquivo novo. Na primeira execução carrega a janela `inicio_carga` até agora.
# Se a API falhar, o notebook falha, e o pipeline não segue para a silver.

# PARAMETERS CELL ********************

agora = ""          # @utcNow() vindo do pipeline
inicio_carga = ""   # só na primeira carga; vazio = último dia

# CELL ********************

import json
import os
from datetime import datetime, timedelta, timezone

import requests
from notebookutils import mssparkutils

URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
MARGEM = timedelta(hours=1)


def iso(t):
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def consultar(params):
    r = requests.get(URL, params={"format": "geojson", **params}, timeout=300)
    if r.status_code == 400 and "exceeds search limit" in r.text:
        ini = datetime.fromisoformat(params["starttime"]).replace(tzinfo=timezone.utc)
        fim = datetime.fromisoformat(params["endtime"]).replace(tzinfo=timezone.utc)
        meio = ini + (fim - ini) / 2
        a = consultar({**params, "endtime": iso(meio)})
        b = consultar({**params, "starttime": iso(meio)})
        vistos = {(f["id"], f["properties"]["updated"]) for f in a["features"]}
        return {"metadata": b["metadata"],
                "features": a["features"] + [f for f in b["features"]
                                             if (f["id"], f["properties"]["updated"]) not in vistos]}
    r.raise_for_status()
    return r.json()

# CELL ********************

agora_dt = datetime.fromisoformat(agora.replace("Z", "+00:00")) if agora else datetime.now(timezone.utc)

if spark.catalog.tableExists("terremotos_silver"):
    marca = spark.sql("SELECT max(updated) AS m FROM terremotos_silver").first()["m"]
else:
    marca = None

if marca is None:
    ini = datetime.fromisoformat(inicio_carga).replace(tzinfo=timezone.utc) if inicio_carga else agora_dt - timedelta(days=1)
    params = {"starttime": iso(ini), "endtime": iso(agora_dt), "includedeleted": "true"}
else:
    params = {"updatedafter": iso(marca.replace(tzinfo=timezone.utc) - MARGEM), "starttime": "1900-01-01",
              "endtime": iso(agora_dt), "includedeleted": "true"}

resposta = consultar(params)

# CELL ********************

relativo = f"Files/bronze/terremotos/dia={agora_dt:%Y-%m-%d}/rodada_{agora_dt:%Y%m%dT%H%M%S}.json"
local = f"/lakehouse/default/{relativo}"
os.makedirs(os.path.dirname(local), exist_ok=True)
with open(local, "w", encoding="utf-8") as f:
    json.dump({"pedido": params, **resposta}, f)

print(len(resposta["features"]), "eventos em", relativo)
mssparkutils.notebook.exit(relativo)
