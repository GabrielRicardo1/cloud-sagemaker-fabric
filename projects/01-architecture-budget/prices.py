"""AWS list prices from the public Price List API (no account, no credentials).

Each service has one JSON file per region at pricing.us-east-1.amazonaws.com.
This module downloads the files of the services used in the scenarios, finds the
SKU of each item by its usagetype and writes a summary to data/aws_prices.json,
with the SKU, the description and the publication date, so any number can be
checked.

The summary keeps its Portuguese schema (itens, faixas, regioes, cambio...),
which budget.py, the calculator and its English dictionary read.

    python prices.py              # uses the cache in data/raw/ if present
    python prices.py --download   # downloads everything again
"""
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

BASE = "https://pricing.us-east-1.amazonaws.com"
HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"
OUTPUT = HERE / "data" / "aws_prices.json"

REGIONS = {"us-east-1": "USE1", "sa-east-1": "SAE1"}
# region names written to the summary (the calculator translates them)
REGION_NAMES = {"us-east-1": "Norte da Virgínia", "sa-east-1": "São Paulo"}

# key (the same as in aws_prices.json and scenarios.json): (offer file, usagetype without the
# region prefix, attribute filter)
ITEMS = {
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

# SageMaker Savings Plan: hourly rate with commitment, no upfront payment
PLANS = {"1yr": "1 year", "3yr": "3 years"}


def _download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=300) as r:
        target.write_bytes(r.read())


def _offer_file(service, region, download):
    path = RAW / f"{service}_{region}.json"
    if download or not path.exists():
        _download(f"{BASE}/offers/v1.0/aws/{service}/current/{region}/index.json", path)
    return json.loads(path.read_text(encoding="utf-8"))


def _plans_file(region, download):
    path = RAW / f"SageMakerSavingsPlans_{region}.json"
    if download or not path.exists():
        index = f"{BASE}/savingsPlan/v1.0/aws/AWSMachineLearningSavingsPlans/current/region_index.json"
        with urllib.request.urlopen(index, timeout=60) as r:
            regions = json.load(r)["regions"]
        version = next(x["versionUrl"] for x in regions if x["regionCode"] == region)
        _download(BASE + version, path)
    return json.loads(path.read_text(encoding="utf-8"))


def tiers(term):
    """Price tiers of an OnDemand term, in order, as (start, end, price, unit, description)."""
    dims = []
    for d in term["priceDimensions"].values():
        end = d.get("endRange", "Inf")
        dims.append((float(d.get("beginRange", 0)),
                     None if end == "Inf" else float(end),
                     float(d["pricePerUnit"]["USD"]),
                     d["unit"], d["description"]))
    return sorted(dims)


def find(offer, usagetype, prefix, attr_filter=None):
    """SKU and tiers of a usagetype. Accepts it with or without the region prefix
    (in us-east-1 many usagetypes come without a prefix). More than one SKU with
    different prices is an error: the filter has to break the tie."""
    targets = {f"{prefix}-{usagetype}", usagetype}
    found = []
    for sku, p in offer["products"].items():
        a = p.get("attributes", {})
        if a.get("usagetype") not in targets:
            continue
        if attr_filter and any(a.get(k) != v for k, v in attr_filter.items()):
            continue
        terms = offer["terms"]["OnDemand"].get(sku)
        if not terms:
            continue
        found.append((sku, tiers(next(iter(terms.values())))))
    if not found:
        return None
    prices = {tuple((f[0], f[1], f[2]) for f in fx) for _, fx in found}
    if len(prices) > 1:
        raise ValueError(f"{usagetype}: {len(found)} SKUs with different prices")
    return found[0]


def savings_plan_rates(plans, prefix):
    """Hourly rate of the SageMaker Savings Plan with no upfront payment, by usagetype and term."""
    products = {p["sku"]: p["attributes"] for p in plans["products"]}
    rates = {}
    for term in plans["terms"]["savingsPlan"]:
        a = products[term["sku"]]
        if a.get("purchaseOption") != "No Upfront" or a.get("purchaseTerm") not in PLANS:
            continue
        for r in term["rates"]:
            ut = r["discountedUsageType"]
            if ut.startswith(prefix + "-"):
                rates.setdefault(ut[len(prefix) + 1:], {})[a["purchaseTerm"]] = float(r["discountedRate"]["price"])
    return rates


def exchange_rate():
    """Latest PTAX selling dollar rate (SGS series 1 from the Central Bank of Brazil). If the
    BCB API does not answer, falls back to the ECB reference rate (frankfurter.app).
    The "fonte" texts are data shown on the calculator, which translates them."""
    try:
        url = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados/ultimos/1?formato=json"
        with urllib.request.urlopen(url, timeout=20) as r:
            last = json.load(r)[0]
        day, month, year = last["data"].split("/")
        return {"data": f"{year}-{month}-{day}", "brl_por_usd": float(last["valor"]), "fonte": "PTAX de venda, Banco Central"}
    except OSError:
        with urllib.request.urlopen("https://api.frankfurter.app/latest?from=USD&to=BRL", timeout=20) as r:
            d = json.load(r)
        return {"data": d["date"], "brl_por_usd": d["rates"]["BRL"], "fonte": "taxa de referência do BCE"}


def build(download=False):
    out = {"gerado_em": date.today().isoformat(), "fonte": BASE,
           "regioes": REGION_NAMES, "itens": {}}
    publication = {}
    for region, prefix in REGIONS.items():
        cache = {}
        plans = savings_plan_rates(_plans_file(region, download), prefix)
        for key, (service, usagetype, attr_filter) in ITEMS.items():
            if service not in cache:
                cache[service] = _offer_file(service, region, download)
                publication[f"{service}/{region}"] = cache[service]["publicationDate"]
            found = find(cache[service], usagetype, prefix, attr_filter)
            item = out["itens"].setdefault(key, {"servico": service, "usagetype": usagetype})
            if found is None:
                item[region] = None
                continue
            sku, fx = found
            item["unidade"] = fx[0][3]
            item[region] = {
                "sku": sku,
                "descricao": fx[0][4],
                "faixas": [[start, end, price] for start, end, price, _, _ in fx],
            }
            if usagetype in plans:
                item[region]["savings_plan"] = plans[usagetype]
    out["publicacao"] = publication
    try:
        out["cambio"] = exchange_rate()
    except OSError as error:
        # no network for either source: keep the last saved exchange rate
        previous = load().get("cambio") if OUTPUT.exists() else None
        print("exchange rate not updated:", error)
        out["cambio"] = previous
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def load():
    return json.loads(OUTPUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    p = build(download="--download" in sys.argv)
    missing = [(k, r) for k, v in p["itens"].items() for r in REGIONS if v.get(r) is None]
    print(f"{len(p['itens'])} items, exchange rate {p['cambio']}")
    for k, r in missing:
        print("no price:", k, r)
