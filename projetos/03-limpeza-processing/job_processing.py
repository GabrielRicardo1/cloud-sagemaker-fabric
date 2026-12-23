"""Sobe os dados e o script para o S3, cria o Processing Job e baixa o resultado.

O curso usa o ScriptProcessor do SDK do SageMaker (versão 2). Aqui o job é criado
direto pela API (boto3 create_processing_job), que é o que o ScriptProcessor faz
por baixo: sobe o script para o S3, declara o script como mais uma entrada do job
e usa python3 como entrypoint. Assim não depende do SDK, que mudou a API inteira
na versão 3, e os testes rodam no moto sem conta.

    python job_processing.py                   # ml.t3.medium, região do aws configure
    python job_processing.py --instancia ml.m5.large

Não foi executado numa conta real (ver README).
"""
import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import boto3

from ambiente_aws import garantir_ambiente

AQUI = Path(__file__).parent
PRECOS = AQUI / "dados" / "preco_processing.json"

# Imagem de scikit-learn mantida pela AWS. Contas por região tiradas de
# sagemaker/core/image_uri_config/sklearn.json (SDK 3.33), conferidas com image_uris.retrieve.
CONTA_IMAGEM = {
    "us-east-1": "683313688378",
    "us-east-2": "257758044811",
    "us-west-2": "246618743249",
    "sa-east-1": "737474898029",
    "eu-west-1": "141502667606",
}
PREFIXO_ENTRADA = "dados/input"
PREFIXO_CODIGO = "codigo"
PREFIXO_SAIDA = "dados/output"
BASE_LOCAL = "/opt/ml/processing"


def imagem_sklearn(regiao, versao="1.2-1"):
    if regiao not in CONTA_IMAGEM:
        raise ValueError(f"região sem conta de imagem cadastrada: {regiao}")
    return f"{CONTA_IMAGEM[regiao]}.dkr.ecr.{regiao}.amazonaws.com/sagemaker-scikit-learn:{versao}-cpu-py3"


def montar_pedido(nome, ambiente, instancia="ml.t3.medium", script="limpa_dados.py", max_segundos=900):
    """Corpo do create_processing_job. Função pura, para dar para testar sem rede."""
    s3 = f"s3://{ambiente['bucket']}"
    return {
        "ProcessingJobName": nome,
        "RoleArn": ambiente["role_arn"],
        "AppSpecification": {
            "ImageUri": imagem_sklearn(ambiente["regiao"]),
            "ContainerEntrypoint": ["python3", f"{BASE_LOCAL}/input/code/{script}"],
        },
        "ProcessingResources": {"ClusterConfig": {
            "InstanceCount": 1, "InstanceType": instancia, "VolumeSizeInGB": 30}},
        "ProcessingInputs": [
            {"InputName": "dados", "S3Input": {
                "S3Uri": f"{s3}/{PREFIXO_ENTRADA}", "LocalPath": f"{BASE_LOCAL}/input/dados",
                "S3DataType": "S3Prefix", "S3InputMode": "File"}},
            {"InputName": "code", "S3Input": {
                "S3Uri": f"{s3}/{PREFIXO_CODIGO}/{nome}/{script}", "LocalPath": f"{BASE_LOCAL}/input/code",
                "S3DataType": "S3Prefix", "S3InputMode": "File"}},
        ],
        "ProcessingOutputConfig": {"Outputs": [
            {"OutputName": "limpos", "S3Output": {
                "S3Uri": f"{s3}/{PREFIXO_SAIDA}/{nome}", "LocalPath": f"{BASE_LOCAL}/output",
                "S3UploadMode": "EndOfJob"}},
        ]},
        "StoppingCondition": {"MaxRuntimeInSeconds": max_segundos},
    }


def preco_hora(instancia, regiao):
    precos = json.loads(PRECOS.read_text(encoding="utf-8"))
    return precos["itens"][regiao][instancia]["usd_hora"]


def atualizar_precos(instancias=("ml.t3.medium", "ml.m5.large", "ml.m5.xlarge"),
                     regioes=("us-east-1", "sa-east-1")):
    """Preço on-demand de Processing pela Price List API pública (não precisa de conta)."""
    prefixo = {"us-east-1": "USE1", "sa-east-1": "SAE1"}
    cache = AQUI.parent / "01-orcamento-arquitetura" / "dados" / "brutos"
    saida = {"fonte": "https://pricing.us-east-1.amazonaws.com", "itens": {}}
    for regiao in regioes:
        arquivo = cache / f"AmazonSageMaker_{regiao}.json"
        if arquivo.exists():
            oferta = json.loads(arquivo.read_text(encoding="utf-8"))
        else:
            url = f"{saida['fonte']}/offers/v1.0/aws/AmazonSageMaker/current/{regiao}/index.json"
            with urllib.request.urlopen(url, timeout=300) as r:
                oferta = json.loads(r.read())
        saida["publicacao"] = oferta["publicationDate"]
        alvo = {f"{prefixo[regiao]}-Processing:{i}": i for i in instancias}
        saida["itens"][regiao] = {}
        for sku, prod in oferta["products"].items():
            inst = alvo.get(prod["attributes"].get("usagetype"))
            if not inst:
                continue
            termo = next(iter(oferta["terms"]["OnDemand"][sku].values()))
            dim = next(iter(termo["priceDimensions"].values()))
            saida["itens"][regiao][inst] = {"usd_hora": float(dim["pricePerUnit"]["USD"]), "sku": sku}
    PRECOS.write_text(json.dumps(saida, indent=2, ensure_ascii=False), encoding="utf-8")
    return saida


def submeter(sessao, amb, instancia="ml.t3.medium", nome=None):
    nome = nome or "limpeza-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    s3 = sessao.client("s3")
    s3.upload_file(str(AQUI / "dados" / "dados_brutos.csv"), amb["bucket"], f"{PREFIXO_ENTRADA}/dados_brutos.csv")
    s3.upload_file(str(AQUI / "limpa_dados.py"), amb["bucket"], f"{PREFIXO_CODIGO}/{nome}/limpa_dados.py")
    sessao.client("sagemaker").create_processing_job(**montar_pedido(nome, amb, instancia))
    return nome


def aguardar_e_baixar(sessao, amb, nome, destino, intervalo=15):
    sm = sessao.client("sagemaker")
    sm.get_waiter("processing_job_completed_or_stopped").wait(
        ProcessingJobName=nome, WaiterConfig={"Delay": intervalo, "MaxAttempts": 120})
    desc = sm.describe_processing_job(ProcessingJobName=nome)
    if desc["ProcessingJobStatus"] != "Completed":
        raise RuntimeError(f"job {nome} terminou como {desc['ProcessingJobStatus']}: {desc.get('FailureReason')}")

    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    s3 = sessao.client("s3")
    for arq in ("dados_limpos.csv", "relatorio.json"):
        s3.download_file(amb["bucket"], f"{PREFIXO_SAIDA}/{nome}/{arq}", str(destino / arq))
    return desc


def executar(instancia="ml.t3.medium", sessao=None, espera_role=10, destino=None):
    sessao = sessao or boto3.Session()
    inicio = time.time()
    amb = garantir_ambiente(sessao, espera=espera_role)
    nome = submeter(sessao, amb, instancia)
    desc = aguardar_e_baixar(sessao, amb, nome, destino or AQUI / "saida_sagemaker")

    resumo = {"job": nome, "status": desc["ProcessingJobStatus"], "total_s": round(time.time() - inicio, 1)}
    # estimativa: duração do processamento x preço de lista por hora
    if desc.get("ProcessingStartTime") and desc.get("ProcessingEndTime"):
        seg = (desc["ProcessingEndTime"] - desc["ProcessingStartTime"]).total_seconds()
        resumo["instancia_s"] = seg
        resumo["custo_usd"] = round(seg / 3600 * preco_hora(instancia, amb["regiao"]), 5)
    return resumo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--instancia", default="ml.t3.medium")
    p.add_argument("--precos", action="store_true", help="só atualiza dados/preco_processing.json")
    a = p.parse_args()
    print(json.dumps(atualizar_precos() if a.precos else executar(a.instancia), indent=2, default=str))
