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

agora = ""          # @utcNow() from the pipeline
inicio_carga = ""   # first load only; empty = last day

# CELL ********************

import json
import os
from datetime import datetime, timedelta, timezone

import requests
from notebookutils import mssparkutils

URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
MARGIN = timedelta(hours=1)


def iso(t):
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def query_api(params):
    r = requests.get(URL, params={"format": "geojson", **params}, timeout=300)
    if r.status_code == 400 and "exceeds search limit" in r.text:
        start = datetime.fromisoformat(params["starttime"]).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(params["endtime"]).replace(tzinfo=timezone.utc)
        middle = start + (end - start) / 2
        a = query_api({**params, "endtime": iso(middle)})
        b = query_api({**params, "starttime": iso(middle)})
        seen = {(f["id"], f["properties"]["updated"]) for f in a["features"]}
        return {"metadata": b["metadata"],
                "features": a["features"] + [f for f in b["features"]
                                             if (f["id"], f["properties"]["updated"]) not in seen]}
    r.raise_for_status()
    return r.json()

# CELL ********************

now_dt = datetime.fromisoformat(agora.replace("Z", "+00:00")) if agora else datetime.now(timezone.utc)

if spark.catalog.tableExists("terremotos_silver"):
    mark = spark.sql("SELECT max(updated) AS m FROM terremotos_silver").first()["m"]
else:
    mark = None

if mark is None:
    start = datetime.fromisoformat(inicio_carga).replace(tzinfo=timezone.utc) if inicio_carga else now_dt - timedelta(days=1)
    params = {"starttime": iso(start), "endtime": iso(now_dt), "includedeleted": "true"}
else:
    params = {"updatedafter": iso(mark.replace(tzinfo=timezone.utc) - MARGIN), "starttime": "1900-01-01",
              "endtime": iso(now_dt), "includedeleted": "true"}

response = query_api(params)

# CELL ********************

relative = f"Files/bronze/terremotos/dia={now_dt:%Y-%m-%d}/rodada_{now_dt:%Y%m%dT%H%M%S}.json"
local = f"/lakehouse/default/{relative}"
os.makedirs(os.path.dirname(local), exist_ok=True)
with open(local, "w", encoding="utf-8") as f:
    json.dump({"pedido": params, **response}, f)

print(len(response["features"]), "events in", relative)
mssparkutils.notebook.exit(relative)
