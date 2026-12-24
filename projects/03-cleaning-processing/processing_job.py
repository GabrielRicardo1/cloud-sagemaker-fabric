"""Uploads the data and the script to S3, creates the Processing Job and downloads the result.

The course uses the SageMaker SDK's ScriptProcessor (version 2). Here the job is created
directly through the API (boto3 create_processing_job), which is what ScriptProcessor does
under the hood: it uploads the script to S3, declares the script as one more job input
and uses python3 as the entrypoint. This way it does not depend on the SDK, whose whole API
changed in version 3, and the tests run on moto without an account.

    python processing_job.py                   # ml.t3.medium, region from aws configure
    python processing_job.py --instance ml.m5.large

Not executed on a real account (see README).
"""
import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import boto3

from aws_setup import ensure_environment

HERE = Path(__file__).parent
# the keys inside this file (fonte, itens, usd_hora, publicacao) are kept as they were saved
PRICES = HERE / "data" / "processing_price.json"

# scikit-learn image maintained by AWS. Accounts per region taken from
# sagemaker/core/image_uri_config/sklearn.json (SDK 3.33), checked with image_uris.retrieve.
IMAGE_ACCOUNT = {
    "us-east-1": "683313688378",
    "us-east-2": "257758044811",
    "us-west-2": "246618743249",
    "sa-east-1": "737474898029",
    "eu-west-1": "141502667606",
}
# S3 prefixes and the input/output names of the job request stay as they were
INPUT_PREFIX = "dados/input"
CODE_PREFIX = "codigo"
OUTPUT_PREFIX = "dados/output"
LOCAL_BASE = "/opt/ml/processing"


def sklearn_image(region, version="1.2-1"):
    if region not in IMAGE_ACCOUNT:
        raise ValueError(f"no image account registered for region: {region}")
    return f"{IMAGE_ACCOUNT[region]}.dkr.ecr.{region}.amazonaws.com/sagemaker-scikit-learn:{version}-cpu-py3"


def build_request(name, env, instance="ml.t3.medium", script="clean_data.py", max_seconds=900):
    """Body of create_processing_job. A pure function, so it can be tested without network."""
    s3 = f"s3://{env['bucket']}"
    return {
        "ProcessingJobName": name,
        "RoleArn": env["role_arn"],
        "AppSpecification": {
            "ImageUri": sklearn_image(env["region"]),
            "ContainerEntrypoint": ["python3", f"{LOCAL_BASE}/input/code/{script}"],
        },
        "ProcessingResources": {"ClusterConfig": {
            "InstanceCount": 1, "InstanceType": instance, "VolumeSizeInGB": 30}},
        "ProcessingInputs": [
            {"InputName": "dados", "S3Input": {
                "S3Uri": f"{s3}/{INPUT_PREFIX}", "LocalPath": f"{LOCAL_BASE}/input/dados",
                "S3DataType": "S3Prefix", "S3InputMode": "File"}},
            {"InputName": "code", "S3Input": {
                "S3Uri": f"{s3}/{CODE_PREFIX}/{name}/{script}", "LocalPath": f"{LOCAL_BASE}/input/code",
                "S3DataType": "S3Prefix", "S3InputMode": "File"}},
        ],
        "ProcessingOutputConfig": {"Outputs": [
            {"OutputName": "limpos", "S3Output": {
                "S3Uri": f"{s3}/{OUTPUT_PREFIX}/{name}", "LocalPath": f"{LOCAL_BASE}/output",
                "S3UploadMode": "EndOfJob"}},
        ]},
        "StoppingCondition": {"MaxRuntimeInSeconds": max_seconds},
    }


def hourly_price(instance, region):
    prices = json.loads(PRICES.read_text(encoding="utf-8"))
    return prices["itens"][region][instance]["usd_hora"]


def update_prices(instances=("ml.t3.medium", "ml.m5.large", "ml.m5.xlarge"),
                  regions=("us-east-1", "sa-east-1")):
    """On-demand Processing price from the public Price List API (no account needed)."""
    prefix = {"us-east-1": "USE1", "sa-east-1": "SAE1"}
    cache = HERE.parent / "01-architecture-budget" / "data" / "raw"
    out = {"fonte": "https://pricing.us-east-1.amazonaws.com", "itens": {}}
    for region in regions:
        file = cache / f"AmazonSageMaker_{region}.json"
        if file.exists():
            offer = json.loads(file.read_text(encoding="utf-8"))
        else:
            url = f"{out['fonte']}/offers/v1.0/aws/AmazonSageMaker/current/{region}/index.json"
            with urllib.request.urlopen(url, timeout=300) as r:
                offer = json.loads(r.read())
        out["publicacao"] = offer["publicationDate"]
        target = {f"{prefix[region]}-Processing:{i}": i for i in instances}
        out["itens"][region] = {}
        for sku, prod in offer["products"].items():
            inst = target.get(prod["attributes"].get("usagetype"))
            if not inst:
                continue
            term = next(iter(offer["terms"]["OnDemand"][sku].values()))
            dim = next(iter(term["priceDimensions"].values()))
            out["itens"][region][inst] = {"usd_hora": float(dim["pricePerUnit"]["USD"]), "sku": sku}
    PRICES.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def submit(session, env, instance="ml.t3.medium", name=None):
    name = name or "limpeza-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    s3 = session.client("s3")
    s3.upload_file(str(HERE / "data" / "raw_data.csv"), env["bucket"], f"{INPUT_PREFIX}/raw_data.csv")
    s3.upload_file(str(HERE / "clean_data.py"), env["bucket"], f"{CODE_PREFIX}/{name}/clean_data.py")
    session.client("sagemaker").create_processing_job(**build_request(name, env, instance))
    return name


def wait_and_download(session, env, name, dest, interval=15):
    sm = session.client("sagemaker")
    sm.get_waiter("processing_job_completed_or_stopped").wait(
        ProcessingJobName=name, WaiterConfig={"Delay": interval, "MaxAttempts": 120})
    desc = sm.describe_processing_job(ProcessingJobName=name)
    if desc["ProcessingJobStatus"] != "Completed":
        raise RuntimeError(f"job {name} ended as {desc['ProcessingJobStatus']}: {desc.get('FailureReason')}")

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    s3 = session.client("s3")
    for file in ("cleaned_data.csv", "report.json"):
        s3.download_file(env["bucket"], f"{OUTPUT_PREFIX}/{name}/{file}", str(dest / file))
    return desc


def run(instance="ml.t3.medium", session=None, role_wait=10, dest=None):
    session = session or boto3.Session()
    start = time.time()
    env = ensure_environment(session, wait=role_wait)
    name = submit(session, env, instance)
    desc = wait_and_download(session, env, name, dest or HERE / "output_sagemaker")

    summary = {"job": name, "status": desc["ProcessingJobStatus"], "total_s": round(time.time() - start, 1)}
    # estimate: processing duration x hourly list price
    if desc.get("ProcessingStartTime") and desc.get("ProcessingEndTime"):
        sec = (desc["ProcessingEndTime"] - desc["ProcessingStartTime"]).total_seconds()
        summary["instance_s"] = sec
        summary["cost_usd"] = round(sec / 3600 * hourly_price(instance, env["region"]), 5)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run the cleaning job on SageMaker Processing.")
    p.add_argument("--instance", default="ml.t3.medium", help="Processing instance type")
    p.add_argument("--prices", action="store_true", help="only refresh data/processing_price.json")
    a = p.parse_args()
    print(json.dumps(update_prices() if a.prices else run(a.instance), indent=2, default=str))
