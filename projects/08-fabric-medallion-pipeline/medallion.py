"""Pipeline bronze, silver e gold dos terremotos do USGS, local, em Delta Lake.

Duas versões lado a lado:

- `rodar_curso`: o que os três notebooks do curso fazem, trocando o Spark do
  Fabric por pandas e o metastore do Lakehouse por tabelas Delta numa pasta.
- `rodar`: a minha, incremental pela data de atualização, com bronze só de
  acréscimo, MERGE na silver e gold recalculada.

`raiz` faz o papel do Lakehouse: `raiz/Files` para arquivos e `raiz/Tables`
para as tabelas Delta, como no OneLake.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import requests
from deltalake import DeltaTable, write_deltalake

URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
LIMITE_API = 20000
# volta na marca d'água para pegar o que a API indexa com atraso; o MERGE torna a repetição inofensiva
MARGEM = timedelta(hours=1)
ARQUIVO_CURSO = "dsa_dados_terremotos.json"

SCHEMA_SILVER = pa.schema([
    ("id", pa.string()),
    ("longitude", pa.float64()),
    ("latitude", pa.float64()),
    ("depth_km", pa.float64()),
    ("title", pa.string()),
    ("place_description", pa.string()),
    ("sig", pa.int64()),
    ("mag", pa.float64()),
    ("magType", pa.string()),
    ("event_type", pa.string()),
    ("status", pa.string()),
    ("net", pa.string()),
    ("ids", pa.string()),
    ("time", pa.timestamp("us", tz="UTC")),
    ("updated", pa.timestamp("us", tz="UTC")),
])


def iso(t):
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def tabela(raiz, nome):
    return Path(raiz) / "Tables" / nome


def ler(raiz, nome, versao=None):
    caminho = tabela(raiz, nome)
    if not DeltaTable.is_deltatable(str(caminho)):
        return None
    dt = DeltaTable(str(caminho))
    if versao is not None:
        dt.load_as_version(versao)
    return dt.to_pyarrow_table().to_pandas()


# ---------------------------------------------------------------- API

class ErroApi(RuntimeError):
    pass


def consultar(params, get=requests.get):
    """GET no /query. Se a janela passa do limite de 20 mil eventos, divide ao meio."""
    r = get(URL, params={"format": "geojson", **params}, timeout=300)
    if r.status_code == 400 and "exceeds search limit" in r.text and "endtime" in params:
        ini = datetime.fromisoformat(params["starttime"]).replace(tzinfo=timezone.utc)
        fim = datetime.fromisoformat(params["endtime"]).replace(tzinfo=timezone.utc)
        if fim - ini < timedelta(minutes=2):
            raise ErroApi(r.text)
        meio = ini + (fim - ini) / 2
        a = consultar({**params, "endtime": iso(meio)}, get)
        b = consultar({**params, "starttime": iso(meio)}, get)
        # o limite de uma janela é inclusivo nos dois lados
        vistos = {(f["id"], f["properties"]["updated"]) for f in a["features"]}
        extra = [f for f in b["features"] if (f["id"], f["properties"]["updated"]) not in vistos]
        return {"metadata": {**b["metadata"], "count": len(a["features"]) + len(extra)},
                "features": a["features"] + extra}
    if r.status_code != 200:
        raise ErroApi(f"{r.status_code}: {r.text[:300]}")
    return r.json()


# ---------------------------------------------------------------- achatar

def achatar(features):
    """Uma linha por evento com os campos que a silver guarda.

    A terceira coordenada do GeoJSON do USGS é a profundidade em km (positiva para
    baixo), não a elevação. Eventos apagados podem vir sem id; esses são descartados.
    Com includedeleted também vêm ids que perderam a origem numa fusão de redes:
    sem hora, sem status e em (0, 0). Entram como apagados.
    """
    linhas = []
    for f in features:
        if not f.get("id"):
            continue
        p = f["properties"]
        c = (f.get("geometry") or {}).get("coordinates") or [None, None, None]
        sem_origem = p.get("time") is None
        linhas.append({
            "id": f["id"], "longitude": c[0], "latitude": c[1], "depth_km": c[2],
            "title": p.get("title"), "place_description": p.get("place"),
            "sig": p.get("sig"), "mag": p.get("mag"), "magType": p.get("magType"),
            "event_type": p.get("type"), "status": "deleted" if sem_origem else p.get("status"),
            "net": p.get("net"),
            "ids": p.get("ids"), "time": p.get("time"), "updated": p.get("updated"),
        })
    df = pd.DataFrame(linhas, columns=SCHEMA_SILVER.names)
    for c in ("time", "updated"):
        df[c] = pd.to_datetime(df[c], unit="ms", utc=True).astype("datetime64[us, UTC]")
    df["sig"] = df["sig"].astype("Int64")
    for c in ("longitude", "latitude", "depth_km", "mag"):
        df[c] = df[c].astype("float64")
    return df


def para_arrow(df, schema=SCHEMA_SILVER):
    return pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False)


def classe_sig(sig):
    """Faixas do notebook gold do curso."""
    return np.select([sig < 100, sig < 500], ["Low", "Moderate"], "High")


# ---------------------------------------------------------------- curso

def rodar_curso(raiz, inicio, fim, get=requests.get):
    """Os três notebooks do curso, na ordem do pipeline do Data Factory.

    Bronze: sobrescreve um arquivo só; se a API falha, imprime e segue.
    Silver: lê esse arquivo e acrescenta na tabela (mode append).
    Gold: lê a silver com time > inicio, classifica e sobrescreve.
    """
    raiz = Path(raiz)
    arquivos = raiz / "Files"
    arquivos.mkdir(parents=True, exist_ok=True)

    r = get(URL, params={"format": "geojson", "starttime": inicio, "endtime": fim}, timeout=300)
    if r.status_code == 200:
        (arquivos / ARQUIVO_CURSO).write_text(json.dumps(r.json()["features"]), encoding="utf-8")
    else:
        print("Falha ao buscar dados. Código de status:", r.status_code)

    features = json.loads((arquivos / ARQUIVO_CURSO).read_text(encoding="utf-8"))
    df = pd.DataFrame({
        "id": [f["id"] for f in features],
        "longitude": [f["geometry"]["coordinates"][0] for f in features],
        "latitude": [f["geometry"]["coordinates"][1] for f in features],
        "elevation": [f["geometry"]["coordinates"][2] for f in features],
        "title": [f["properties"]["title"] for f in features],
        "place_description": [f["properties"]["place"] for f in features],
        "sig": [f["properties"]["sig"] for f in features],
        "mag": [f["properties"]["mag"] for f in features],
        "magType": [f["properties"]["magType"] for f in features],
        "time": [f["properties"]["time"] for f in features],
        "updated": [f["properties"]["updated"] for f in features],
    })
    for c in ("time", "updated"):
        df[c] = pd.to_datetime(df[c], unit="ms", utc=True).astype("datetime64[us, UTC]")
    for c in ("longitude", "latitude", "elevation", "mag"):
        df[c] = df[c].astype("float64")
    write_deltalake(tabela(raiz, "dsa_terremotos_silver"), df, mode="append")

    silver = ler(raiz, "dsa_terremotos_silver")
    corte = pd.Timestamp(inicio, tz="UTC")
    gold = silver[silver["time"] > corte].copy()
    gold["sig_class"] = classe_sig(gold["sig"])
    write_deltalake(tabela(raiz, "dsa_terremotos_gold"), gold, mode="overwrite", schema_mode="overwrite")
    return r.status_code


# ---------------------------------------------------------------- minha versão

def marca_dagua(raiz):
    """Maior `updated` já gravado na silver, ou None na primeira rodada."""
    silver = ler(raiz, "terremotos_silver")
    if silver is None or silver.empty:
        return None
    return silver["updated"].max().to_pydatetime()


def pedido_incremental(marca, agora, inicio_carga):
    """Parâmetros da próxima consulta.

    Na primeira rodada, carga da janela pedida. Depois, tudo que mudou desde a
    marca d'água, de qualquer data de origem (starttime antigo; o padrão da API
    seria só os últimos 30 dias), com os eventos apagados.
    """
    if marca is None:
        return {"starttime": iso(inicio_carga), "endtime": iso(agora), "includedeleted": "true"}
    return {"updatedafter": iso(marca - MARGEM), "starttime": "1900-01-01",
            "endtime": iso(agora), "includedeleted": "true"}


def gravar_bronze(raiz, resposta, agora, params):
    """Cada rodada vira um arquivo novo; nada é sobrescrito."""
    pasta = Path(raiz) / "Files" / "bronze" / "terremotos" / f"dia={agora:%Y-%m-%d}"
    pasta.mkdir(parents=True, exist_ok=True)
    arquivo = pasta / f"rodada_{agora:%Y%m%dT%H%M%S}.json"
    arquivo.write_text(json.dumps({"pedido": params, **resposta}), encoding="utf-8")
    return arquivo


def mesclar_silver(raiz, df):
    """MERGE pelo id: insere o novo, troca só se a versão que chegou é mais recente."""
    caminho = tabela(raiz, "terremotos_silver")
    # a mesma resposta pode trazer o evento duas vezes (janelas divididas); fica a última versão
    df = df.sort_values("updated").drop_duplicates("id", keep="last")
    fonte = para_arrow(df)
    if not DeltaTable.is_deltatable(str(caminho)):
        write_deltalake(caminho, fonte, mode="overwrite")
        return {"inseridas": len(df), "atualizadas": 0}
    m = (DeltaTable(str(caminho))
         .merge(fonte, "t.id = s.id", source_alias="s", target_alias="t")
         .when_matched_update_all(predicate="s.updated > t.updated")
         .when_not_matched_insert_all()
         .execute())
    return {"inseridas": m["num_target_rows_inserted"], "atualizadas": m["num_target_rows_updated"]}


def apelidos(silver):
    """ids que viraram apelido de outro evento.

    Quando duas redes registram o mesmo tremor, o USGS junta as duas origens e um
    dos ids passa a ser o preferido; o campo `ids` do evento lista todos. Um id
    antigo guardado na silver que aparece no `ids` de outro evento é o mesmo tremor.
    A versão antiga pode listar o id novo também, então só conta quem foi atualizado
    depois. A mesma regra está no notebook gold do Fabric.
    """
    s = silver[["id", "ids", "updated", "status"]]
    donos = s[s["status"] != "deleted"].assign(
        apelido=lambda d: d["ids"].fillna("").str.strip(",").str.split(",")).explode("apelido")
    donos = donos[(donos["apelido"] != "") & (donos["apelido"] != donos["id"])]
    j = donos.merge(s, left_on="apelido", right_on="id", suffixes=("_dono", ""))
    return sorted(j.loc[j["updated_dono"] > j["updated"], "id"].unique())


def montar_gold(raiz):
    """Gold recalculada da silver: sem apagados e sem apelidos, com a classe do curso."""
    silver = ler(raiz, "terremotos_silver")
    fora = set(apelidos(silver))
    gold = silver[(silver["status"] != "deleted") & ~silver["id"].isin(fora)].copy()
    gold["sig_class"] = classe_sig(gold["sig"].astype("float64"))
    gold = gold.drop(columns=["ids"]).sort_values("time").reset_index(drop=True)
    write_deltalake(tabela(raiz, "terremotos_gold"), gold, mode="overwrite", schema_mode="overwrite")
    return gold


def rodar(raiz, agora, inicio_carga=None, buscar=consultar):
    """Uma execução do pipeline. Se a API falhar, a exceção sobe e nada é gravado."""
    marca = marca_dagua(raiz)
    params = pedido_incremental(marca, agora, inicio_carga or agora - timedelta(days=1))
    resposta = buscar(params)
    bronze = gravar_bronze(raiz, resposta, agora, params)
    contagem = mesclar_silver(raiz, achatar(resposta["features"]))
    gold = montar_gold(raiz)
    return {"bronze": bronze.name, "recebidos": len(resposta["features"]), **contagem, "gold": len(gold)}
