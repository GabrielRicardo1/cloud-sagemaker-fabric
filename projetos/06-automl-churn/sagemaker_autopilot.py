"""Versão do projeto 6 para a AWS, só com boto3. Não foi executada: não tenho conta.

Sobe treino e teste, roda o Autopilot com o F1 explícito e limite de tempo, lista
todos os candidatos (com paginação), avalia o melhor no teste com batch transform
em vez de endpoint e apaga o modelo no fim.

    python sagemaker_autopilot.py --bucket meu-bucket --role arn:aws:iam::123:role/sm
"""
import argparse
import io
import time
from datetime import datetime, timezone

import boto3
import pandas as pd

from churn import ALVO, carregar, dividir_curso, metricas, rotulo


def pedido_automl(nome, bucket, prefixo, role, max_candidatos=20, max_segundos=3600):
    return {
        "AutoMLJobName": nome,
        "InputDataConfig": [{
            "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/{prefixo}/treino"}},
            "TargetAttributeName": ALVO,
            "ContentType": "text/csv;header=present",
        }],
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{prefixo}/saida"},
        "ProblemType": "BinaryClassification",
        "AutoMLJobObjective": {"MetricName": "F1"},
        "AutoMLJobConfig": {"CompletionCriteria": {"MaxCandidates": max_candidatos,
                                                   "MaxAutoMLJobRuntimeInSeconds": max_segundos}},
        "RoleArn": role,
    }


def esperar_job(sm, nome, intervalo=30):
    while True:
        d = sm.describe_auto_ml_job(AutoMLJobName=nome)
        if d["AutoMLJobStatus"] in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(intervalo)
    if d["AutoMLJobStatus"] != "Completed":
        raise RuntimeError(d.get("FailureReason", d["AutoMLJobStatus"]))
    return d


def candidatos(sm, nome):
    """Todos os candidatos. Sem paginar, a resposta traz 10; o curso mostra 10 de 20."""
    linhas = []
    for pagina in sm.get_paginator("list_candidates_for_auto_ml_job").paginate(AutoMLJobName=nome):
        for c in pagina["Candidates"]:
            obj = c.get("FinalAutoMLJobObjectiveMetric", {})
            linhas.append({"candidato": c["CandidateName"], "f1 validação": obj.get("Value"),
                           "status": c["CandidateStatus"],
                           "algoritmo": c["InferenceContainers"][1]["Image"].rsplit("/", 1)[-1]
                           if len(c.get("InferenceContainers", [])) > 1 else None})
    return pd.DataFrame(linhas).sort_values("f1 validação", ascending=False)


def pedido_transform(nome, modelo, entrada, saida, instancia="ml.m5.large"):
    """Avaliar 1.000 linhas não pede endpoint: o batch transform liga, pontua e desliga."""
    return {
        "TransformJobName": nome,
        "ModelName": modelo,
        "TransformInput": {"DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": entrada}},
                           "ContentType": "text/csv", "SplitType": "Line"},
        "TransformOutput": {"S3OutputPath": saida, "AssembleWith": "Line", "Accept": "text/csv"},
        "TransformResources": {"InstanceType": instancia, "InstanceCount": 1},
    }


def subir_csv(s3, df, bucket, chave, cabecalho):
    s3.put_object(Bucket=bucket, Key=chave, Body=df.to_csv(index=False, header=cabecalho).encode())


def ler_csv(s3, uri, colunas):
    bucket, _, chave = uri.removeprefix("s3://").partition("/")
    corpo = s3.get_object(Bucket=bucket, Key=chave)["Body"].read()
    return pd.read_csv(io.BytesIO(corpo), header=None, names=colunas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--role", required=True)
    ap.add_argument("--regiao", default="us-east-1")
    ap.add_argument("--prefixo", default="automl-churn")
    a = ap.parse_args()

    sessao = boto3.Session(region_name=a.regiao)
    sm, s3 = sessao.client("sagemaker"), sessao.client("s3")
    marca = datetime.now(timezone.utc).strftime("%d-%H-%M-%S")
    job, modelo, transform = f"automl-churn-{marca}", f"automl-churn-{marca}-modelo", f"automl-churn-{marca}-teste"

    treino, teste = dividir_curso(carregar())
    subir_csv(s3, treino, a.bucket, f"{a.prefixo}/treino/treino.csv", cabecalho=True)
    # o modelo de inferência recebe as colunas sem o alvo e sem cabeçalho
    subir_csv(s3, teste.drop(columns=ALVO), a.bucket, f"{a.prefixo}/teste/teste.csv", cabecalho=False)

    sm.create_auto_ml_job(**pedido_automl(job, a.bucket, a.prefixo, a.role))
    melhor = esperar_job(sm, job)["BestCandidate"]
    print(candidatos(sm, job).to_string(index=False))

    sm.create_model(ModelName=modelo, Containers=melhor["InferenceContainers"], ExecutionRoleArn=a.role)
    try:
        saida = f"s3://{a.bucket}/{a.prefixo}/previsoes"
        sm.create_transform_job(**pedido_transform(transform, modelo, f"s3://{a.bucket}/{a.prefixo}/teste", saida))
        sm.get_waiter("transform_job_completed_or_stopped").wait(TransformJobName=transform)
        prev = ler_csv(s3, f"{saida}/teste.csv.out", ["previsto"])
        pred = (prev.previsto == "True.").astype(int).to_numpy()
        print(metricas(rotulo(teste), pred))
    finally:
        sm.delete_model(ModelName=modelo)


if __name__ == "__main__":
    main()
