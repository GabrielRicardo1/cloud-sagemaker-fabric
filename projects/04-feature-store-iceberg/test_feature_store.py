import math

import boto3
import numpy as np
import pandas as pd
import pytest
from botocore.stub import Stubber

from analise import auc, carregar, checar, historico_clientes
from loja import Loja, compactar, definicoes, ponto_no_tempo, segundos
from sagemaker_feature_store import (apagar, grupos_da_execucao, pedido_criacao, registro,
                                     sql_ponto_no_tempo)


@pytest.fixture(scope="module")
def dados():
    d = carregar()
    d["historico"] = historico_clientes(d["pedidos"])
    return d


def cli(nome):
    return boto3.client(nome, region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")


def versoes(*linhas):
    return pd.DataFrame(linhas, columns=["id_cliente", "event_time", "valor"])


def test_definicoes_seguem_a_api():
    df = pd.DataFrame({"id_cliente": ["C1"], "idade_18-29": [1], "nota": [0.5], "event_time": ["2024-01-01T00:00:00Z"]})
    assert [d["FeatureType"] for d in definicoes(df)] == ["String", "Integral", "Fractional", "String"]
    with pytest.raises(TypeError):
        definicoes(pd.DataFrame({"x": [True]}))
    with pytest.raises(ValueError):
        definicoes(pd.DataFrame({"write_time": [1]}))
    with pytest.raises(ValueError):
        definicoes(pd.DataFrame({"idade 18": [1]}))


def test_formato_do_event_time():
    assert segundos("2024-11-27T04:57:49.698Z") - segundos("2024-11-27T04:57:49Z") == pytest.approx(0.698)
    for ruim in ["2024-11-27 04:57:49Z", "2024-11-27T04:57:49.69Z", "2024-11-27T04:57:49+00:00"]:
        with pytest.raises(ValueError):
            segundos(ruim)


def test_online_guarda_o_mais_recente_e_offline_guarda_tudo(tmp_path):
    loja = Loja(tmp_path)
    v = versoes(("C1", "2024-01-02T00:00:00.000Z", 2.0))
    loja.criar_grupo("g", v, "id_cliente")
    loja.ingerir("g", v)
    # chega depois um registro mais antigo: é histórico, não muda a online
    loja.ingerir("g", versoes(("C1", "2024-01-01T00:00:00.000Z", 1.0)))
    assert loja.obter("g", "C1")["valor"] == 2.0
    assert sorted(loja.offline("g").valor) == [1.0, 2.0]
    loja.ingerir("g", versoes(("C1", "2024-01-03T00:00:00.000Z", 3.0)))
    assert loja.obter("g", "C1")["valor"] == 3.0
    assert loja.obter("g", "C9") is None


def test_apagar_grupo_deixa_a_offline(tmp_path):
    loja = Loja(tmp_path)
    v = versoes(("C1", "2024-01-02T00:00:00.000Z", 2.0))
    loja.criar_grupo("fsdsa-g", v, "id_cliente")
    loja.ingerir("fsdsa-g", v)
    loja.apagar_grupo("fsdsa-g")
    assert loja.listar() == []
    assert len(loja.tabela_por_nome("offline.fsdsa_g").scan().to_arrow()) == 1


def test_ponto_no_tempo_estrito_e_inclusivo():
    feats = versoes(("C1", "2024-01-01T00:00:00.000Z", 1.0), ("C1", "2024-01-02T00:00:00.000Z", 2.0))
    feats["write_time"] = feats["api_invocation_time"] = pd.Timestamp("2024-01-03", tz="UTC")
    eventos = pd.DataFrame({"id_pedido": ["O1", "O2", "O3"], "id_cliente": "C1",
                            "event_time": ["2023-12-31T00:00:00.000Z", "2024-01-02T00:00:00.000Z",
                                           "2024-01-05T00:00:00.000Z"]})
    sql = lambda inc: sql_ponto_no_tempo("eventos", "features", "id_cliente", "id_pedido",
                                         ["id_pedido", "id_cliente", "event_time"], ["valor"], inclusive=inc)
    estrito = ponto_no_tempo(eventos, feats, sql(False)).set_index("id_pedido").valor
    inclusivo = ponto_no_tempo(eventos, feats, sql(True)).set_index("id_pedido").valor
    assert math.isnan(estrito["O1"]) and estrito["O2"] == 1.0 and estrito["O3"] == 2.0
    assert inclusivo["O2"] == 2.0


def test_historico_conta_os_pedidos_do_mesmo_instante():
    o = pd.DataFrame({"id_cliente": ["C1"] * 4, "novo_pedido": [1, 0, 1, 1],
                      "event_time": ["t1", "t2", "t2", "t3"]})
    h = historico_clientes(o)
    assert list(h.pedidos_ate_agora) == [1, 3, 4]
    assert list(h.taxa_novo) == pytest.approx([1, 2 / 3, 3 / 4])


def test_dados_do_curso(dados):
    c = checar(dados)
    assert (c["clientes"], c["produtos"], c["pedidos"]) == (10000, 17001, 100000)
    assert c["clientes sem faixa de idade"] == 131
    assert c["produtos que nunca foram pedidos"] == 43
    assert c["produtos com mais de uma categoria"] == 0
    assert c["pedidos com cliente desconhecido"] == c["pedidos com produto desconhecido"] == 0
    assert len(dados["historico"]) == 99911


def test_juncao_no_tempo_nao_ve_o_futuro(dados):
    o, h = dados["pedidos"], dados["historico"].copy()
    h["write_time"] = h["api_invocation_time"] = pd.Timestamp("2024-11-28", tz="UTC")
    cols = ["id_pedido", "id_cliente", "event_time", "novo_pedido"]
    base = ponto_no_tempo(o, h, sql_ponto_no_tempo("eventos", "features", "id_cliente", "id_pedido", cols,
                                                    ["pedidos_ate_agora", "taxa_novo"]))
    assert len(base) == len(o)
    # mesmo resultado do merge_asof do pandas sem casar o mesmo instante
    o2 = o.assign(t=pd.to_datetime(o.event_time)).sort_values("t")
    h2 = h.assign(t=pd.to_datetime(h.event_time)).sort_values("t")
    ref = pd.merge_asof(o2, h2[["t", "id_cliente", "taxa_novo"]], on="t", by="id_cliente",
                        allow_exact_matches=False)
    junto = base.merge(ref[["id_pedido", "taxa_novo"]], on="id_pedido", suffixes=("", "_ref"))
    assert np.allclose(junto.taxa_novo.fillna(-1), junto.taxa_novo_ref.fillna(-1))
    # primeiro pedido de cada cliente fica sem histórico
    assert base.taxa_novo.isna().sum() >= 10000
    assert auc(base) == pytest.approx(0.5, abs=0.01)


def test_compactar_mantem_linhas_e_viagem_no_tempo(tmp_path, dados):
    loja = Loja(tmp_path)
    h = dados["historico"].head(3000)
    loja.criar_grupo("h", h, "id_cliente")
    for i in range(0, 3000, 1000):
        loja.ingerir("h", h.iloc[i:i + 1000], alvo=("offline",))
    t = loja.tabela("h")
    primeiro = t.snapshots()[0].snapshot_id
    antes = loja.offline("h").sort_values(["id_cliente", "event_time"]).reset_index(drop=True)
    compactar(t)
    depois = loja.offline("h").sort_values(["id_cliente", "event_time"]).reset_index(drop=True)
    assert len(loja.tabela("h").inspect.files()) == 1
    pd.testing.assert_frame_equal(antes, depois)
    assert len(loja.offline("h", snapshot_id=primeiro)) == 1000


def test_pedido_de_criacao_passa_na_validacao_do_boto3(dados):
    sm = cli("sagemaker")
    with Stubber(sm) as s:
        s.add_response("create_feature_group", {"FeatureGroupArn": "arn:aws:sagemaker:us-east-1:123456789012:x"})
        sm.create_feature_group(**pedido_criacao("fsdsa-clientes-01-01-00-00", dados["clientes"], "id_cliente",
                                                 "bucket", "fs", "arn:aws:iam::123456789012:role/sm"))
        s.assert_no_pending_responses()


def test_apaga_so_os_grupos_do_prefixo_em_todas_as_paginas():
    sm = cli("sagemaker")
    resumo = lambda n: {"FeatureGroupName": n, "FeatureGroupArn": f"arn:{n}", "CreationTime": 0,
                        "FeatureGroupStatus": "Created"}
    with Stubber(sm) as s:
        s.add_response("list_feature_groups",
                       {"FeatureGroupSummaries": [resumo("fsdsa-a"), resumo("outro-fsdsa-b")], "NextToken": "p2"},
                       {"NameContains": "fsdsa-"})
        s.add_response("list_feature_groups", {"FeatureGroupSummaries": [resumo("fsdsa-c")]},
                       {"NameContains": "fsdsa-", "NextToken": "p2"})
        assert grupos_da_execucao(sm, "fsdsa-") == ["fsdsa-a", "fsdsa-c"]


def test_apagar_com_limpeza_da_offline():
    sm, s3, glue = cli("sagemaker"), cli("s3"), cli("glue")
    desc = {"FeatureGroupArn": "arn:x", "FeatureGroupName": "fsdsa-a", "RecordIdentifierFeatureName": "id",
            "EventTimeFeatureName": "event_time", "FeatureDefinitions": [{"FeatureName": "id", "FeatureType": "String"}],
            "CreationTime": 0, "NextToken": "",
            "OfflineStoreConfig": {"S3StorageConfig": {"S3Uri": "s3://b/fs", "ResolvedOutputS3Uri": "s3://b/fs/123/x"},
                                   "DataCatalogConfig": {"TableName": "fsdsa_a_1", "Catalog": "AwsDataCatalog",
                                                         "Database": "sagemaker_featurestore"}}}
    with Stubber(sm) as a, Stubber(s3) as b, Stubber(glue) as c:
        a.add_response("describe_feature_group", desc, {"FeatureGroupName": "fsdsa-a"})
        a.add_response("delete_feature_group", {}, {"FeatureGroupName": "fsdsa-a"})
        b.add_response("list_objects_v2", {"Contents": [{"Key": "fs/123/x/data/1.parquet"}]},
                       {"Bucket": "b", "Prefix": "fs/123/x"})
        b.add_response("delete_objects", {}, {"Bucket": "b", "Delete": {"Objects": [{"Key": "fs/123/x/data/1.parquet"}]}})
        c.add_response("delete_table", {}, {"DatabaseName": "sagemaker_featurestore", "Name": "fsdsa_a_1"})
        apagar(sm, s3, glue, ["fsdsa-a"], limpar_offline=True)
        for st in (a, b, c):
            st.assert_no_pending_responses()


def test_registro_em_texto_sem_nulos():
    assert registro({"id": "C1", "n": 3, "x": float("nan"), "y": None, "z": 0.25}) == [
        {"FeatureName": "id", "ValueAsString": "C1"}, {"FeatureName": "n", "ValueAsString": "3"},
        {"FeatureName": "z", "ValueAsString": "0.25"}]
