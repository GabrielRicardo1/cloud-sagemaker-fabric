import boto3
import numpy as np
import pytest
from botocore.stub import Stubber

import churn as c
from sagemaker_autopilot import candidatos, pedido_automl, pedido_transform


@pytest.fixture(scope="module")
def df():
    return c.carregar()


def cli():
    return boto3.client("sagemaker", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")


def test_dados_do_curso(df):
    conf = c.conferir(df)
    assert conf["linhas"] == 5000
    assert conf["churn"] == pytest.approx(0.4996)
    assert conf["telefones distintos"] == 4999
    assert conf["estados"] == 51 and conf["códigos de área"] == 33
    assert conf["estados com mais de um código de área"] == 0


def test_divisao_igual_a_do_curso(df):
    tr, te = c.dividir_curso(df)
    assert (len(tr), len(te)) == (4000, 1000)
    assert not set(tr.index) & set(te.index)
    # o relatório do Autopilot conta 2.004 False. e 1.996 True. no treino
    assert (tr[c.ALVO] == "True.").sum() == 1996


def test_atributos_sem_estado_e_telefone(df):
    x = c.atributos(df)
    assert "State" not in x and "Phone" not in x
    assert set(x["Int'l Plan"].unique()) <= {0.0, 1.0}
    assert x.shape[1] == 18


def test_traducao_dos_hiperparametros():
    m = c.xgb_com({"num_round": 100, "eta": 0.1, "lambda": 1.0, "alpha": 0.0, "max_depth": 3})
    p = m.get_params()
    assert (p["n_estimators"], p["learning_rate"], p["reg_lambda"], p["max_depth"]) == (100, 0.1, 1.0, 3)


def test_busca_fica_nas_faixas_do_autopilot(df):
    tr, _ = c.dividir_curso(df)
    est = c.buscar(c.atributos(tr).head(400), c.rotulo(tr)[:400], n=3)
    for t in est.trials:
        for nome, (lo, hi, _) in c.FAIXAS_AUTOPILOT.items():
            assert lo <= t.params[nome] <= hi


def test_metricas_a_mao():
    y, p = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])
    m = c.metricas(y, p)
    assert m["acurácia"] == m["precisão"] == m["recall"] == m["f1"] == 0.5


def test_pedido_automl_valido_e_com_f1_explicito():
    sm = cli()
    pedido = pedido_automl("automl-churn-1", "b", "p", "arn:aws:iam::123456789012:role/sm")
    assert pedido["AutoMLJobObjective"] == {"MetricName": "F1"}
    assert pedido["AutoMLJobConfig"]["CompletionCriteria"]["MaxAutoMLJobRuntimeInSeconds"] == 3600
    with Stubber(sm) as s:
        s.add_response("create_auto_ml_job", {"AutoMLJobArn": "arn:aws:sagemaker:us-east-1:123456789012:automl-job/x"})
        sm.create_auto_ml_job(**pedido)


def test_candidatos_lidos_em_todas_as_paginas():
    sm = cli()

    def cand(n, f1):
        return {"CandidateName": f"c{n}", "CandidateStatus": "Completed", "ObjectiveStatus": "Succeeded",
                "CandidateSteps": [], "CreationTime": 0, "LastModifiedTime": 0,
                "FinalAutoMLJobObjectiveMetric": {"MetricName": "validation:f1_binary", "Value": f1},
                "InferenceContainers": [{"Image": "a/sklearn", "ModelDataUrl": "s3://b/m"},
                                        {"Image": "a/sagemaker-xgboost:1.3-1", "ModelDataUrl": "s3://b/m"}]}

    with Stubber(sm) as s:
        s.add_response("list_candidates_for_auto_ml_job",
                       {"Candidates": [cand(i, 0.80 + i / 100) for i in range(10)], "NextToken": "p2"},
                       {"AutoMLJobName": "j"})
        s.add_response("list_candidates_for_auto_ml_job",
                       {"Candidates": [cand(i, 0.80 + i / 100) for i in range(10, 20)]},
                       {"AutoMLJobName": "j", "NextToken": "p2"})
        tab = candidatos(sm, "j")
    assert len(tab) == 20
    assert tab.iloc[0]["candidato"] == "c19"
    assert tab.iloc[0]["algoritmo"] == "sagemaker-xgboost:1.3-1"


def test_pedido_de_transform_valido():
    sm = cli()
    with Stubber(sm) as s:
        s.add_response("create_transform_job", {"TransformJobArn": "arn:aws:sagemaker:us-east-1:123456789012:t/x"})
        sm.create_transform_job(**pedido_transform("t", "m", "s3://b/teste", "s3://b/prev"))
