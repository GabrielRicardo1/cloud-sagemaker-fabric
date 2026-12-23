"""Preços de lista da AWS tirados da Price List API pública (sem conta, sem credencial).

Cada serviço tem um arquivo JSON por região em pricing.us-east-1.amazonaws.com.
Este módulo baixa os arquivos dos serviços usados nos cenários, acha o SKU de
cada item pelo usagetype e grava um resumo em dados/precos_aws.json, com o SKU,
a descrição e a data de publicação, para dar para conferir qualquer número.

    python precos.py            # usa o cache em dados/brutos/ se existir
    python precos.py --baixar   # baixa tudo de novo
"""
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

BASE = "https://pricing.us-east-1.amazonaws.com"
AQUI = Path(__file__).parent
BRUTOS = AQUI / "dados" / "brutos"
SAIDA = AQUI / "dados" / "precos_aws.json"

REGIOES = {"us-east-1": "USE1", "sa-east-1": "SAE1"}
NOMES_REGIAO = {"us-east-1": "Norte da Virgínia", "sa-east-1": "São Paulo"}

# chave: (arquivo de oferta, usagetype sem o prefixo da região, filtro de atributos)
ITENS = {
    "s3_standard": ("AmazonS3", "TimedStorage-ByteHrs", None),
    "s3_ia": ("AmazonS3", "TimedStorage-SIA-ByteHrs", None),
    "s3_glacier_ir": ("AmazonS3", "TimedStorage-GIR-ByteHrs", None),
    "s3_put": ("AmazonS3", "Requests-Tier1", None),
    "s3_get": ("AmazonS3", "Requests-Tier2", None),
    "glue_etl": ("AWSGlue", "ETL-DPU-Hour", None),
    "glue_crawler": ("AWSGlue", "Crawler-DPU-Hour", None),
    "athena_tb": ("AmazonAthena", "DataScannedInTB", None),
    "qs_author": ("AmazonQuickSight", "Author-Pro-Enterprise-Month", None),
    "qs_reader": ("AmazonQuickSight", "Reader-Enterprise-Month", None),
    "qs_spice": ("AmazonQuickSight", "QS-Enterprise-SPICE", None),
    "cw_logs": ("AmazonCloudWatch", "DataProcessing-Bytes", None),
    "secrets": ("AWSSecretsManager", "AWSSecretsManager-Secrets", None),
    "kinesis_hora": ("AmazonKinesis", "OnDemand-StreamHour", None),
    "kinesis_entrada": ("AmazonKinesis", "OnDemand-BilledIncomingBytes", None),
    "kinesis_leitura": ("AmazonKinesis", "OnDemand-BilledOutgoingBytes", None),
    "firehose_kds": ("AmazonKinesisFirehose", "StreamsSourceBilledBytes", None),
    "firehose_parquet": ("AmazonKinesisFirehose", "DFCBilledBytes", None),
    "lambda_gbs": ("AWSLambda", "Lambda-GB-Second", None),
    "lambda_req": ("AWSLambda", "Request", None),
    "apigw_http": ("AmazonApiGateway", "ApiGatewayHttpRequest", None),
    "sm_studio": ("AmazonSageMaker", "Studio:JupyterLab-ml.m5.xlarge", None),
    "sm_treino_m5": ("AmazonSageMaker", "Train:ml.m5.2xlarge", None),
    "sm_endpoint_m5": ("AmazonSageMaker", "Host:ml.m5.xlarge", None),
    "sm_treino_p4d": ("AmazonSageMaker", "Train:ml.p4d.24xlarge", None),
    "sm_endpoint_g5": ("AmazonSageMaker", "Host:ml.g5.48xlarge", None),
    "sm_lote_g5": ("AmazonSageMaker", "Tsform:ml.g5.2xlarge", None),
    "redshift_rpu": ("AmazonRedshift", "Redshift:ServerlessUsage", None),
    "redshift_rms": ("AmazonRedshift", "RMS:Serverless", None),
    "emr_vcpu": ("ElasticMapReduce", "EMR-SERVERLESS-vCPUHours", None),
    "emr_mem": ("ElasticMapReduce", "EMR-SERVERLESS-MemoryGBHours", None),
    "aoss_indexacao": ("AmazonES", "IndexingOCU", None),
    "aoss_busca": ("AmazonES", "SearchOCU", None),
    "bedrock_llama70_in": ("AmazonBedrock", "Llama3-3-70B-input-tokens", None),
    "bedrock_llama70_out": ("AmazonBedrock", "Llama3-3-70B-output-tokens", None),
    "saida_internet": ("AWSDataTransfer", "DataTransfer-Out-Bytes", {"toLocation": "External"}),
}

# Savings Plan de SageMaker: taxa por hora com compromisso, sem pagamento adiantado
PLANOS = {"1yr": "1 ano", "3yr": "3 anos"}


def _baixar(url, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=300) as r:
        destino.write_bytes(r.read())


def _arquivo(servico, regiao, baixar):
    caminho = BRUTOS / f"{servico}_{regiao}.json"
    if baixar or not caminho.exists():
        _baixar(f"{BASE}/offers/v1.0/aws/{servico}/current/{regiao}/index.json", caminho)
    return json.loads(caminho.read_text(encoding="utf-8"))


def _arquivo_planos(regiao, baixar):
    caminho = BRUTOS / f"SageMakerSavingsPlans_{regiao}.json"
    if baixar or not caminho.exists():
        indice = f"{BASE}/savingsPlan/v1.0/aws/AWSMachineLearningSavingsPlans/current/region_index.json"
        with urllib.request.urlopen(indice, timeout=60) as r:
            regioes = json.load(r)["regions"]
        versao = next(x["versionUrl"] for x in regioes if x["regionCode"] == regiao)
        _baixar(BASE + versao, caminho)
    return json.loads(caminho.read_text(encoding="utf-8"))


def faixas(termo):
    """Faixas de preço de um termo OnDemand, em ordem, como (início, fim, preço)."""
    dims = []
    for d in termo["priceDimensions"].values():
        fim = d.get("endRange", "Inf")
        dims.append((float(d.get("beginRange", 0)),
                     None if fim == "Inf" else float(fim),
                     float(d["pricePerUnit"]["USD"]),
                     d["unit"], d["description"]))
    return sorted(dims)


def achar(oferta, usagetype, prefixo, filtro=None):
    """SKU e faixas de um usagetype. Aceita com e sem o prefixo da região
    (na us-east-1 vários usagetypes vêm sem prefixo). Se houver mais de um SKU
    com preços diferentes, é erro: o filtro precisa desempatar."""
    alvos = {f"{prefixo}-{usagetype}", usagetype}
    achados = []
    for sku, p in oferta["products"].items():
        a = p.get("attributes", {})
        if a.get("usagetype") not in alvos:
            continue
        if filtro and any(a.get(k) != v for k, v in filtro.items()):
            continue
        termos = oferta["terms"]["OnDemand"].get(sku)
        if not termos:
            continue
        achados.append((sku, faixas(next(iter(termos.values())))))
    if not achados:
        return None
    precos = {tuple((f[0], f[1], f[2]) for f in fx) for _, fx in achados}
    if len(precos) > 1:
        raise ValueError(f"{usagetype}: {len(achados)} SKUs com preços diferentes")
    return achados[0]


def taxas_savings_plan(planos, prefixo):
    """Taxa por hora do SageMaker Savings Plan sem entrada, por usagetype e prazo."""
    produtos = {p["sku"]: p["attributes"] for p in planos["products"]}
    taxas = {}
    for termo in planos["terms"]["savingsPlan"]:
        a = produtos[termo["sku"]]
        if a.get("purchaseOption") != "No Upfront" or a.get("purchaseTerm") not in PLANOS:
            continue
        for r in termo["rates"]:
            ut = r["discountedUsageType"]
            if ut.startswith(prefixo + "-"):
                taxas.setdefault(ut[len(prefixo) + 1:], {})[a["purchaseTerm"]] = float(r["discountedRate"]["price"])
    return taxas


def cambio():
    """Último dólar PTAX de venda (série 1 do SGS do Banco Central). Se a API do BCB
    não responder, usa a taxa de referência do BCE (frankfurter.app)."""
    try:
        url = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados/ultimos/1?formato=json"
        with urllib.request.urlopen(url, timeout=20) as r:
            ultimo = json.load(r)[0]
        dia, mes, ano = ultimo["data"].split("/")
        return {"data": f"{ano}-{mes}-{dia}", "brl_por_usd": float(ultimo["valor"]), "fonte": "PTAX de venda, Banco Central"}
    except OSError:
        with urllib.request.urlopen("https://api.frankfurter.app/latest?from=USD&to=BRL", timeout=20) as r:
            d = json.load(r)
        return {"data": d["date"], "brl_por_usd": d["rates"]["BRL"], "fonte": "taxa de referência do BCE"}


def montar(baixar=False):
    saida = {"gerado_em": date.today().isoformat(), "fonte": BASE,
             "regioes": NOMES_REGIAO, "itens": {}}
    publicacao = {}
    for regiao, prefixo in REGIOES.items():
        cache = {}
        planos = taxas_savings_plan(_arquivo_planos(regiao, baixar), prefixo)
        for chave, (servico, usagetype, filtro) in ITENS.items():
            if servico not in cache:
                cache[servico] = _arquivo(servico, regiao, baixar)
                publicacao[f"{servico}/{regiao}"] = cache[servico]["publicationDate"]
            achado = achar(cache[servico], usagetype, prefixo, filtro)
            item = saida["itens"].setdefault(chave, {"servico": servico, "usagetype": usagetype})
            if achado is None:
                item[regiao] = None
                continue
            sku, fx = achado
            item["unidade"] = fx[0][3]
            item[regiao] = {
                "sku": sku,
                "descricao": fx[0][4],
                "faixas": [[ini, fim, preco] for ini, fim, preco, _, _ in fx],
            }
            if usagetype in planos:
                item[regiao]["savings_plan"] = planos[usagetype]
    saida["publicacao"] = publicacao
    try:
        saida["cambio"] = cambio()
    except OSError as erro:
        # sem rede para as duas fontes: fica o último câmbio salvo
        anterior = carregar().get("cambio") if SAIDA.exists() else None
        print("câmbio não atualizado:", erro)
        saida["cambio"] = anterior
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(saida, ensure_ascii=False, indent=1), encoding="utf-8")
    return saida


def carregar():
    return json.loads(SAIDA.read_text(encoding="utf-8"))


if __name__ == "__main__":
    p = montar(baixar="--baixar" in sys.argv)
    faltando = [(k, r) for k, v in p["itens"].items() for r in REGIOES if v.get(r) is None]
    print(f"{len(p['itens'])} itens, câmbio {p['cambio']}")
    for k, r in faltando:
        print("sem preço:", k, r)
