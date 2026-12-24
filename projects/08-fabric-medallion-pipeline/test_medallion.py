import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from medalhao import (ErroApi, achatar, apelidos, classe_sig, consultar, ler, marca_dagua,
                      pedido_incremental, rodar, rodar_curso)

AQUI = Path(__file__).parent
T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def ms(t):
    return int(t.timestamp() * 1000)


def evento(id_, horas, mag=2.0, atualizado=None, status="reviewed", ids=None, tipo="earthquake"):
    t = T0 + timedelta(hours=horas)
    return {"type": "Feature", "id": id_,
            "geometry": {"type": "Point", "coordinates": [-150.0, 61.0, 12.5]},
            "properties": {"mag": mag, "place": "x", "time": ms(t),
                           "updated": ms(atualizado or t + timedelta(minutes=5)),
                           "status": status, "sig": int(round(mag * 100 * mag / 6.5)), "net": id_[:2],
                           "ids": ids or f",{id_},", "magType": "ml", "type": tipo,
                           "title": f"M {mag} - x"}}


class Resposta:
    def __init__(self, status, corpo):
        self.status_code = status
        self._corpo = corpo
        self.text = corpo if isinstance(corpo, str) else json.dumps(corpo)
        self.ok = status == 200

    def json(self):
        return self._corpo


class ApiFalsa:
    """Responde ao /query como o USGS: filtros de tempo, updatedafter, apagados e limite."""

    def __init__(self, eventos, limite=20000):
        self.eventos = eventos
        self.limite = limite
        self.falhar = False
        self.pedidos = []

    def __call__(self, url, params, timeout):
        self.pedidos.append(dict(params))
        if self.falhar:
            return Resposta(503, "Service Unavailable")

        def quando(chave):
            v = params.get(chave)
            return ms(datetime.fromisoformat(v).replace(tzinfo=timezone.utc)) if v else None

        ini, fim, depois = quando("starttime"), quando("endtime"), quando("updatedafter")
        sel = [e for e in self.eventos
               if (ini is None or e["properties"]["time"] >= ini)
               and (fim is None or e["properties"]["time"] <= fim)
               and (depois is None or e["properties"]["updated"] > depois)
               and (params.get("includedeleted") == "true" or e["properties"]["status"] != "deleted")]
        if len(sel) > self.limite:
            return Resposta(400, f"{len(sel)} matching events exceeds search limit of {self.limite}.")
        return Resposta(200, {"metadata": {"count": len(sel)}, "features": copy.deepcopy(sel)})


def buscar_com(api):
    return lambda params: consultar(params, get=api)


def test_achatar_profundidade_e_tempo():
    sem_id = evento("x", 1)
    sem_id["id"] = ""
    df = achatar([evento("ak1", 1), sem_id])
    assert list(df["id"]) == ["ak1"]
    assert df.loc[0, "depth_km"] == 12.5
    assert df.loc[0, "time"] == pd.Timestamp(T0 + timedelta(hours=1))
    assert str(df["time"].dt.tz) == "UTC"


def test_classe_sig_do_curso():
    assert list(classe_sig(pd.Series([0, 99, 100, 499, 500]))) == ["Low", "Low", "Moderate", "Moderate", "High"]


def test_curso_duplica_a_cada_execucao(tmp_path):
    api = ApiFalsa([evento("ak1", 1), evento("ak2", 2)])
    for _ in range(3):
        rodar_curso(tmp_path, "2026-11-30", "2026-12-02", get=api)
    assert len(ler(tmp_path, "dsa_terremotos_silver")) == 6
    gold = ler(tmp_path, "dsa_terremotos_gold")
    assert gold["id"].value_counts().to_dict() == {"ak1": 3, "ak2": 3}


def test_curso_segue_quando_a_api_falha(tmp_path, capsys):
    api = ApiFalsa([evento("ak1", 1)])
    rodar_curso(tmp_path, "2026-11-30", "2026-12-02", get=api)
    api.falhar = True
    assert rodar_curso(tmp_path, "2026-11-30", "2026-12-02", get=api) == 503
    assert "Falha" in capsys.readouterr().out
    # o arquivo velho é lido de novo e acrescentado
    assert len(ler(tmp_path, "dsa_terremotos_silver")) == 2


def test_rodar_e_idempotente(tmp_path):
    api = ApiFalsa([evento("ak1", 1), evento("ak2", 2)])
    agora = T0 + timedelta(hours=3)
    rodar(tmp_path, agora, T0, buscar_com(api))
    rodar(tmp_path, agora + timedelta(minutes=15), T0, buscar_com(api))
    assert len(ler(tmp_path, "terremotos_silver")) == 2
    assert len(ler(tmp_path, "terremotos_gold")) == 2
    assert len(list((tmp_path / "Files" / "bronze").rglob("*.json"))) == 2


def test_revisao_troca_a_versao(tmp_path):
    api = ApiFalsa([evento("ak1", 1, mag=2.0)])
    rodar(tmp_path, T0 + timedelta(hours=2), T0, buscar_com(api))
    api.eventos = [evento("ak1", 1, mag=3.1, atualizado=T0 + timedelta(hours=20))]
    rodar(tmp_path, T0 + timedelta(hours=21), T0, buscar_com(api))
    s = ler(tmp_path, "terremotos_silver")
    assert len(s) == 1 and s.loc[0, "mag"] == 3.1


def test_versao_velha_nao_sobrescreve(tmp_path):
    novo = evento("ak1", 1, mag=3.1, atualizado=T0 + timedelta(hours=20))
    api = ApiFalsa([novo])
    rodar(tmp_path, T0 + timedelta(hours=21), T0, buscar_com(api))
    from medalhao import mesclar_silver
    r = mesclar_silver(tmp_path, achatar([evento("ak1", 1, mag=2.0)]))
    assert r["atualizadas"] == 0
    assert ler(tmp_path, "terremotos_silver").loc[0, "mag"] == 3.1


def test_apagado_sai_da_gold(tmp_path):
    api = ApiFalsa([evento("ak1", 1), evento("ak2", 2)])
    rodar(tmp_path, T0 + timedelta(hours=3), T0, buscar_com(api))
    api.eventos[1] = evento("ak2", 2, status="deleted", atualizado=T0 + timedelta(hours=30))
    rodar(tmp_path, T0 + timedelta(hours=31), T0, buscar_com(api))
    assert list(ler(tmp_path, "terremotos_gold")["id"]) == ["ak1"]
    assert "deleted" in set(ler(tmp_path, "terremotos_silver")["status"])


def test_incremental_pega_revisao_de_evento_antigo(tmp_path):
    api = ApiFalsa([evento("ak1", 1)])
    rodar(tmp_path, T0 + timedelta(hours=2), T0, buscar_com(api))
    # 90 dias depois o evento é revisado; uma janela de datas recentes nunca mais o veria
    depois = T0 + timedelta(days=90)
    api.eventos = [evento("ak1", 1, mag=2.6, atualizado=depois)]
    rodar(tmp_path, depois + timedelta(hours=1), buscar=buscar_com(api))
    assert ler(tmp_path, "terremotos_gold").loc[0, "mag"] == 2.6
    assert api.pedidos[-1]["starttime"] == "1900-01-01"


def test_marca_dagua_volta_a_margem(tmp_path):
    assert pedido_incremental(None, T0, T0 - timedelta(days=1))["starttime"] == "2026-11-30T00:00:00"
    api = ApiFalsa([evento("ak1", 1)])
    rodar(tmp_path, T0 + timedelta(hours=2), T0, buscar_com(api))
    m = marca_dagua(tmp_path)
    assert pedido_incremental(m, T0 + timedelta(hours=3), None)["updatedafter"] == "2026-12-01T00:05:00"


def test_id_preferido_que_muda(tmp_path):
    api = ApiFalsa([evento("ak1", 1)])
    rodar(tmp_path, T0 + timedelta(hours=2), T0, buscar_com(api))
    # a rede us assume o evento e ak1 vira apelido; a versão antiga continua na silver
    api.eventos = [evento("us9", 1, mag=2.3, ids=",us9,ak1,", atualizado=T0 + timedelta(hours=5))]
    rodar(tmp_path, T0 + timedelta(hours=6), T0, buscar_com(api))
    assert len(ler(tmp_path, "terremotos_silver")) == 2
    assert list(ler(tmp_path, "terremotos_gold")["id"]) == ["us9"]


def test_id_que_perde_a_origem_vira_apagado(tmp_path):
    api = ApiFalsa([evento("ak1", 1)])
    rodar(tmp_path, T0 + timedelta(hours=2), T0, buscar_com(api))
    # como vem do USGS: sem hora, sem status, em (0, 0), e listado pelo evento que ficou
    residuo = evento("ak1", 1, atualizado=T0 + timedelta(hours=9), ids=",av7,ak1,")
    residuo["properties"].update(time=None, status=None, mag=None)
    residuo["geometry"]["coordinates"] = [0, 0, None]
    ficou = evento("av7", 1, mag=2.2, ids=",av7,ak1,", atualizado=T0 + timedelta(hours=8))
    api.eventos = [residuo, ficou]
    api.eventos[0]["properties"]["time"] = None
    rodar(tmp_path, T0 + timedelta(hours=10), T0, buscar=lambda p: {"features": copy.deepcopy(api.eventos)})
    assert list(ler(tmp_path, "terremotos_gold")["id"]) == ["av7"]


def test_apelido_quando_a_versao_antiga_ja_lista_o_novo():
    s = pd.DataFrame({"id": ["ak1", "us9"], "ids": [",ak1,us9,", ",us9,ak1,"], "status": ["reviewed"] * 2,
                      "updated": pd.to_datetime([1, 2], unit="h", utc=True)})
    assert apelidos(s) == ["ak1"]


def test_falha_da_api_nao_grava_nada(tmp_path):
    api = ApiFalsa([evento("ak1", 1)])
    rodar(tmp_path, T0 + timedelta(hours=2), T0, buscar_com(api))
    api.falhar = True
    with pytest.raises(ErroApi):
        rodar(tmp_path, T0 + timedelta(hours=3), T0, buscar_com(api))
    assert len(list((tmp_path / "Files" / "bronze").rglob("*.json"))) == 1
    assert len(ler(tmp_path, "terremotos_silver")) == 1


def test_janela_acima_do_limite_e_dividida():
    eventos = [evento(f"ak{i}", i * 0.5) for i in range(40)]
    api = ApiFalsa(eventos, limite=7)
    r = consultar({"starttime": "2026-12-01T00:00:00", "endtime": "2026-12-02T00:00:00"}, get=api)
    assert sorted(f["id"] for f in r["features"]) == sorted(e["id"] for e in eventos)
    assert r["metadata"]["count"] == 40
    assert len(api.pedidos) > 1


def test_historico_delta_uma_versao_por_rodada(tmp_path):
    from deltalake import DeltaTable
    api = ApiFalsa([evento("ak1", 1, mag=2.0)])
    rodar(tmp_path, T0 + timedelta(hours=2), T0, buscar_com(api))
    api.eventos = [evento("ak1", 1, mag=3.0, atualizado=T0 + timedelta(hours=3))]
    rodar(tmp_path, T0 + timedelta(hours=4), T0, buscar_com(api))
    dt = DeltaTable(str(tmp_path / "Tables" / "terremotos_silver"))
    assert dt.version() == 1
    assert ler(tmp_path, "terremotos_silver", versao=0).loc[0, "mag"] == 2.0


def test_definicao_do_pipeline_do_fabric():
    p = json.loads((AQUI / "fabric" / "pipeline.json").read_text(encoding="utf-8"))
    atividades = {a["name"]: a for a in p["properties"]["activities"]}
    assert set(atividades) == {"bronze", "silver", "gold"}
    assert atividades["silver"]["dependsOn"] == [{"activity": "bronze", "dependencyConditions": ["Succeeded"]}]
    assert atividades["gold"]["dependsOn"] == [{"activity": "silver", "dependencyConditions": ["Succeeded"]}]
    assert all(a["type"] == "TridentNotebook" for a in atividades.values())
    # todo parâmetro passado para um notebook existe no pipeline
    params = set(p["properties"].get("parameters", {}))
    for a in atividades.values():
        for v in a["typeProperties"].get("parameters", {}).values():
            texto = json.dumps(v)
            for nome in params:
                texto = texto.replace(f"pipeline().parameters.{nome}", "")
            assert "pipeline().parameters." not in texto


def test_notebooks_do_fabric_compilam():
    for f in sorted((AQUI / "fabric").glob("*.py")):
        compile(f.read_text(encoding="utf-8"), str(f), "exec")


def celula_com(arquivo, trecho):
    """Código da célula do notebook do Fabric que contém o trecho."""
    texto = (AQUI / "fabric" / arquivo).read_text(encoding="utf-8")
    celulas = [c.split("\n", 1)[1] for c in texto.split("# CELL ********************")[1:]]
    return next(c.split("# METADATA ****")[0] for c in celulas if trecho in c)


def test_spark_achata_igual_ao_pandas(tmp_path):
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    ns = {}
    exec(celula_com("02_silver.py", "def achatar_spark"), ns)
    achatar_spark = ns["achatar_spark"]
    spark = SparkSession.builder.master("local[1]").config("spark.sql.session.timeZone", "UTC").getOrCreate()
    feats = [evento("ak1", 1, mag=2.1), evento("us2", 2, mag=4.4)]
    caminho = tmp_path / "bronze.json"
    caminho.write_text(json.dumps({"features": feats}), encoding="utf-8")
    sp = achatar_spark(spark.read.option("multiline", "true").json(str(caminho))).toPandas()
    pd_ = achatar(feats)
    assert list(sp["id"]) == list(pd_["id"])
    assert list(sp["depth_km"]) == list(pd_["depth_km"])
    assert list(sp["mag"]) == list(pd_["mag"])
    assert [t.isoformat() for t in pd.to_datetime(sp["time"], utc=True)] == [t.isoformat() for t in pd_["time"]]
