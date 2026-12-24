"""AWS version of project 4, boto3 only. Not executed: I have no AWS account.

Creates the groups with the offline store in Iceberg, ingests with PutRecord, reads from the
online store, builds the training base in Athena with the same query that runs in local DuckDB
and deletes only the groups of this run.

    python sagemaker_feature_store.py --bucket my-bucket --role arn:aws:iam::123:role/sm
"""
import argparse
import io
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import boto3
import pandas as pd

from analysis import customer_history, load
from store import feature_definitions

PREFIX = "fsdsa-"
# group names keep the keys of analysis.load() (the Portuguese entity names of the course data)
GROUPS = {"clientes": "id_cliente", "produtos": "id_produto", "pedidos": "id_pedido", "historico": "id_cliente"}


def create_request(name, df, id_, bucket, s3_prefix, role, table_format="Iceberg"):
    return {
        "FeatureGroupName": name,
        "RecordIdentifierFeatureName": id_,
        "EventTimeFeatureName": "event_time",
        "FeatureDefinitions": feature_definitions(df),
        "OnlineStoreConfig": {"EnableOnlineStore": True},
        "OfflineStoreConfig": {"S3StorageConfig": {"S3Uri": f"s3://{bucket}/{s3_prefix}"}, "TableFormat": table_format},
        "RoleArn": role,
    }


def wait_until_created(sm, name, interval=5, timeout=900):
    start = time.time()
    while True:
        status = sm.describe_feature_group(FeatureGroupName=name)["FeatureGroupStatus"]
        if status != "Creating":
            break
        if time.time() - start > timeout:
            raise TimeoutError(name)
        time.sleep(interval)
    if status != "Created":
        raise RuntimeError(f"{name} ended as {status}")


def to_record(row):
    """PutRecord takes every value as a string; null values are left out of the record."""
    rec = []
    for k, v in row.items():
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        rec.append({"FeatureName": k, "ValueAsString": str(v)})
    return rec


def ingest(rt, name, df, threads=16):
    def put(row):
        rt.put_record(FeatureGroupName=name, Record=to_record(row))

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(put, df.to_dict("records")))


def run_groups(sm, prefix):
    """Paginated list filtered by the prefix. The course deletes everything the first
    page of list_feature_groups returns, from any project in the account."""
    names = []
    for page in sm.get_paginator("list_feature_groups").paginate(NameContains=prefix):
        names += [g["FeatureGroupName"] for g in page["FeatureGroupSummaries"]
                  if g["FeatureGroupName"].startswith(prefix)]
    return names


def delete_groups(sm, s3, glue, names, clean_offline=False):
    """DeleteFeatureGroup does not delete what went to S3 nor the Glue table."""
    for name in names:
        desc = sm.describe_feature_group(FeatureGroupName=name)
        sm.delete_feature_group(FeatureGroupName=name)
        if not clean_offline:
            continue
        off = desc["OfflineStoreConfig"]
        uri = off["S3StorageConfig"]["ResolvedOutputS3Uri"]
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=key):
            objs = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if objs:
                s3.delete_objects(Bucket=bucket, Delete={"Objects": objs})
        cat = off["DataCatalogConfig"]
        glue.delete_table(DatabaseName=cat["Database"], Name=cat["TableName"])


def point_in_time_sql(events, features, id_, key, event_columns, feature_columns, inclusive=False):
    """For each event, the latest version of the feature before it.
    With inclusive=True the version of the same instant also counts, and it may already contain the event itself.
    event_time is an ISO string with milliseconds; in that format comparing strings is comparing times.
    The deleted-record marker (is_deleted) has null features, so deletes are honored here too."""
    op = "<=" if inclusive else "<"
    ce = ", ".join(f'e."{c}"' for c in event_columns)
    cf = ", ".join(f'f."{c}"' for c in feature_columns)
    output = ", ".join(f'"{c}"' for c in event_columns + feature_columns)
    return f"""
with candidates as (
    select {ce}, {cf},
           row_number() over (
               partition by e."{key}"
               order by f."event_time" desc, f."write_time" desc, f."api_invocation_time" desc
           ) as rn
    from {events} e
    left join {features} f
      on f."{id_}" = e."{id_}" and f."event_time" {op} e."event_time"
)
select {output} from candidates where rn = 1
"""


def run_athena_query(athena, s3, sql, database, output, interval=2):
    qid = athena.start_query_execution(
        QueryString=sql, QueryExecutionContext={"Database": database}, ResultConfiguration={"OutputLocation": output}
    )["QueryExecutionId"]
    while True:
        st = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
        if st["State"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(interval)
    if st["State"] != "SUCCEEDED":
        raise RuntimeError(st.get("StateChangeReason", st["State"]))
    bucket, _, key = output.removeprefix("s3://").partition("/")
    body = s3.get_object(Bucket=bucket, Key=f"{key.rstrip('/')}/{qid}.csv")["Body"].read()
    return pd.read_csv(io.BytesIO(body))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--role", required=True)
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--s3-prefix", default="feature-store-p4")
    ap.add_argument("--clean-offline", action="store_true")
    a = ap.parse_args()

    session = boto3.Session(region_name=a.region)
    sm, rt = session.client("sagemaker"), session.client("sagemaker-featurestore-runtime")
    s3, glue, athena = session.client("s3"), session.client("glue"), session.client("athena")

    d = load()
    d["historico"] = customer_history(d["pedidos"])
    stamp = datetime.now(timezone.utc).strftime("%m-%d-%H-%M")
    names = {k: f"{PREFIX}{k}-{stamp}" for k in GROUPS}

    try:
        for k, id_ in GROUPS.items():
            sm.create_feature_group(**create_request(names[k], d[k], id_, a.bucket, a.s3_prefix, a.role))
        for name in names.values():
            wait_until_created(sm, name)
        for k in GROUPS:
            ingest(rt, names[k], d[k])

        print(rt.get_record(FeatureGroupName=names["clientes"], RecordIdentifierValueAsString="C1")["Record"])

        # replication to the offline store takes a few minutes
        cat = {k: sm.describe_feature_group(FeatureGroupName=n)["OfflineStoreConfig"]["DataCatalogConfig"]
               for k, n in names.items()}
        output = f"s3://{a.bucket}/{a.s3_prefix}/athena/"
        target = len(d["historico"])
        while True:
            n = run_athena_query(athena, s3, f'select count(*) as n from "{cat["historico"]["TableName"]}"',
                                 cat["historico"]["Database"], output).n[0]
            if n >= target:
                break
            time.sleep(60)

        sql = point_in_time_sql(
            f'"{cat["pedidos"]["TableName"]}"', f'"{cat["historico"]["TableName"]}"', "id_cliente", "id_pedido",
            ["id_pedido", "id_cliente", "id_produto", "event_time", "novo_pedido"],
            ["pedidos_ate_agora", "taxa_novo"],
        )
        base = run_athena_query(athena, s3, sql, cat["pedidos"]["Database"], output)
        print(base.shape)
    finally:
        # only the ones from this run, and only those that were actually created
        created = [n for n in run_groups(sm, PREFIX) if n in names.values()]
        delete_groups(sm, s3, glue, created, a.clean_offline)


if __name__ == "__main__":
    main()
