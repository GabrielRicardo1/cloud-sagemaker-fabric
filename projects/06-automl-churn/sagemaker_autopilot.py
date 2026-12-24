"""AWS version of project 6, boto3 only. Not executed: I have no AWS account.

Uploads train and test, runs Autopilot with an explicit F1 objective and a time
limit, lists every candidate (with pagination), scores the best one on the test
set with batch transform instead of an endpoint and deletes the model at the end.

    python sagemaker_autopilot.py --bucket my-bucket --role arn:aws:iam::123:role/sm
"""
import argparse
import io
import time
from datetime import datetime, timezone

import boto3
import pandas as pd

from churn import TARGET, course_split, labels, load, metrics


def automl_request(name, bucket, prefix, role, max_candidates=20, max_seconds=3600):
    return {
        "AutoMLJobName": name,
        "InputDataConfig": [{
            "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/{prefix}/treino"}},
            "TargetAttributeName": TARGET,
            "ContentType": "text/csv;header=present",
        }],
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{prefix}/saida"},
        "ProblemType": "BinaryClassification",
        "AutoMLJobObjective": {"MetricName": "F1"},
        "AutoMLJobConfig": {"CompletionCriteria": {"MaxCandidates": max_candidates,
                                                   "MaxAutoMLJobRuntimeInSeconds": max_seconds}},
        "RoleArn": role,
    }


def wait_for_job(sm, name, interval=30):
    while True:
        d = sm.describe_auto_ml_job(AutoMLJobName=name)
        if d["AutoMLJobStatus"] in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(interval)
    if d["AutoMLJobStatus"] != "Completed":
        raise RuntimeError(d.get("FailureReason", d["AutoMLJobStatus"]))
    return d


def candidates(sm, name):
    """Every candidate. Without pagination the response has 10; the course shows 10 of 20."""
    rows = []
    for page in sm.get_paginator("list_candidates_for_auto_ml_job").paginate(AutoMLJobName=name):
        for c in page["Candidates"]:
            obj = c.get("FinalAutoMLJobObjectiveMetric", {})
            rows.append({"candidate": c["CandidateName"], "validation f1": obj.get("Value"),
                         "status": c["CandidateStatus"],
                         "algorithm": c["InferenceContainers"][1]["Image"].rsplit("/", 1)[-1]
                         if len(c.get("InferenceContainers", [])) > 1 else None})
    return pd.DataFrame(rows).sort_values("validation f1", ascending=False)


def transform_request(name, model, input_uri, output_uri, instance="ml.m5.large"):
    """Scoring 1,000 rows does not need an endpoint: batch transform starts, scores and shuts down."""
    return {
        "TransformJobName": name,
        "ModelName": model,
        "TransformInput": {"DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": input_uri}},
                           "ContentType": "text/csv", "SplitType": "Line"},
        "TransformOutput": {"S3OutputPath": output_uri, "AssembleWith": "Line", "Accept": "text/csv"},
        "TransformResources": {"InstanceType": instance, "InstanceCount": 1},
    }


def upload_csv(s3, df, bucket, key, header):
    s3.put_object(Bucket=bucket, Key=key, Body=df.to_csv(index=False, header=header).encode())


def read_csv(s3, uri, columns):
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    return pd.read_csv(io.BytesIO(body), header=None, names=columns)


def main():
    ap = argparse.ArgumentParser(description="Runs project 6 on SageMaker Autopilot.")
    ap.add_argument("--bucket", required=True, help="S3 bucket for data and outputs")
    ap.add_argument("--role", required=True, help="ARN of the SageMaker execution role")
    ap.add_argument("--region", default="us-east-1", help="AWS region")
    ap.add_argument("--prefix", default="automl-churn", help="S3 key prefix")
    a = ap.parse_args()

    session = boto3.Session(region_name=a.region)
    sm, s3 = session.client("sagemaker"), session.client("s3")
    stamp = datetime.now(timezone.utc).strftime("%d-%H-%M-%S")
    job, model, transform = f"automl-churn-{stamp}", f"automl-churn-{stamp}-modelo", f"automl-churn-{stamp}-teste"

    train, test = course_split(load())
    upload_csv(s3, train, a.bucket, f"{a.prefix}/treino/treino.csv", header=True)
    # the inference model receives the columns without the target and without a header
    upload_csv(s3, test.drop(columns=TARGET), a.bucket, f"{a.prefix}/teste/teste.csv", header=False)

    sm.create_auto_ml_job(**automl_request(job, a.bucket, a.prefix, a.role))
    best = wait_for_job(sm, job)["BestCandidate"]
    print(candidates(sm, job).to_string(index=False))

    sm.create_model(ModelName=model, Containers=best["InferenceContainers"], ExecutionRoleArn=a.role)
    try:
        output = f"s3://{a.bucket}/{a.prefix}/previsoes"
        sm.create_transform_job(**transform_request(transform, model, f"s3://{a.bucket}/{a.prefix}/teste", output))
        sm.get_waiter("transform_job_completed_or_stopped").wait(TransformJobName=transform)
        pred_df = read_csv(s3, f"{output}/teste.csv.out", ["predicted"])
        pred = (pred_df.predicted == "True.").astype(int).to_numpy()
        print(metrics(labels(test), pred))
    finally:
        sm.delete_model(ModelName=model)


if __name__ == "__main__":
    main()
