import math

import boto3
import numpy as np
import pandas as pd
import pytest
from botocore.stub import Stubber

from analysis import auc, check, customer_history, load
from store import Store, compact, feature_definitions, point_in_time, to_seconds
from sagemaker_feature_store import (create_request, delete_groups, point_in_time_sql, run_groups,
                                     to_record)


@pytest.fixture(scope="module")
def data():
    d = load()
    d["historico"] = customer_history(d["pedidos"])
    return d


def client(name):
    return boto3.client(name, region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")


def versions(*rows):
    return pd.DataFrame(rows, columns=["id_cliente", "event_time", "valor"])


def test_definitions_follow_the_api():
    df = pd.DataFrame({"id_cliente": ["C1"], "idade_18-29": [1], "nota": [0.5], "event_time": ["2024-01-01T00:00:00Z"]})
    assert [d["FeatureType"] for d in feature_definitions(df)] == ["String", "Integral", "Fractional", "String"]
    with pytest.raises(TypeError):
        feature_definitions(pd.DataFrame({"x": [True]}))
    with pytest.raises(ValueError):
        feature_definitions(pd.DataFrame({"write_time": [1]}))
    with pytest.raises(ValueError):
        feature_definitions(pd.DataFrame({"idade 18": [1]}))


def test_event_time_format():
    assert to_seconds("2024-11-27T04:57:49.698Z") - to_seconds("2024-11-27T04:57:49Z") == pytest.approx(0.698)
    for bad in ["2024-11-27 04:57:49Z", "2024-11-27T04:57:49.69Z", "2024-11-27T04:57:49+00:00"]:
        with pytest.raises(ValueError):
            to_seconds(bad)


def test_online_keeps_the_latest_and_offline_keeps_everything(tmp_path):
    store = Store(tmp_path)
    v = versions(("C1", "2024-01-02T00:00:00.000Z", 2.0))
    store.create_group("g", v, "id_cliente")
    store.ingest("g", v)
    # an older record arrives later: it is history and does not change the online store
    store.ingest("g", versions(("C1", "2024-01-01T00:00:00.000Z", 1.0)))
    assert store.get_record("g", "C1")["valor"] == 2.0
    assert sorted(store.offline("g").valor) == [1.0, 2.0]
    store.ingest("g", versions(("C1", "2024-01-03T00:00:00.000Z", 3.0)))
    assert store.get_record("g", "C1")["valor"] == 3.0
    assert store.get_record("g", "C9") is None


def test_delete_group_keeps_the_offline_table(tmp_path):
    store = Store(tmp_path)
    v = versions(("C1", "2024-01-02T00:00:00.000Z", 2.0))
    store.create_group("fsdsa-g", v, "id_cliente")
    store.ingest("fsdsa-g", v)
    store.delete_group("fsdsa-g")
    assert store.list_groups() == []
    assert len(store.table_by_name("offline.fsdsa_g").scan().to_arrow()) == 1


def test_point_in_time_strict_and_inclusive():
    feats = versions(("C1", "2024-01-01T00:00:00.000Z", 1.0), ("C1", "2024-01-02T00:00:00.000Z", 2.0))
    feats["write_time"] = feats["api_invocation_time"] = pd.Timestamp("2024-01-03", tz="UTC")
    events = pd.DataFrame({"id_pedido": ["O1", "O2", "O3"], "id_cliente": "C1",
                           "event_time": ["2023-12-31T00:00:00.000Z", "2024-01-02T00:00:00.000Z",
                                          "2024-01-05T00:00:00.000Z"]})
    sql = lambda inc: point_in_time_sql("events", "features", "id_cliente", "id_pedido",
                                        ["id_pedido", "id_cliente", "event_time"], ["valor"], inclusive=inc)
    strict = point_in_time(events, feats, sql(False)).set_index("id_pedido").valor
    inclusive = point_in_time(events, feats, sql(True)).set_index("id_pedido").valor
    assert math.isnan(strict["O1"]) and strict["O2"] == 1.0 and strict["O3"] == 2.0
    assert inclusive["O2"] == 2.0


def test_history_counts_orders_of_the_same_instant():
    o = pd.DataFrame({"id_cliente": ["C1"] * 4, "novo_pedido": [1, 0, 1, 1],
                      "event_time": ["t1", "t2", "t2", "t3"]})
    h = customer_history(o)
    assert list(h.pedidos_ate_agora) == [1, 3, 4]
    assert list(h.taxa_novo) == pytest.approx([1, 2 / 3, 3 / 4])


def test_course_data(data):
    c = check(data)
    assert (c["customers"], c["products"], c["orders"]) == (10000, 17001, 100000)
    assert c["customers without an age band"] == 131
    assert c["products never ordered"] == 43
    assert c["products with more than one category"] == 0
    assert c["orders with an unknown customer"] == c["orders with an unknown product"] == 0
    assert len(data["historico"]) == 99911


def test_point_in_time_join_does_not_see_the_future(data):
    o, h = data["pedidos"], data["historico"].copy()
    h["write_time"] = h["api_invocation_time"] = pd.Timestamp("2024-11-28", tz="UTC")
    cols = ["id_pedido", "id_cliente", "event_time", "novo_pedido"]
    base = point_in_time(o, h, point_in_time_sql("events", "features", "id_cliente", "id_pedido", cols,
                                                 ["pedidos_ate_agora", "taxa_novo"]))
    assert len(base) == len(o)
    # same result as pandas merge_asof without matching the same instant
    o2 = o.assign(t=pd.to_datetime(o.event_time)).sort_values("t")
    h2 = h.assign(t=pd.to_datetime(h.event_time)).sort_values("t")
    ref = pd.merge_asof(o2, h2[["t", "id_cliente", "taxa_novo"]], on="t", by="id_cliente",
                        allow_exact_matches=False)
    joined = base.merge(ref[["id_pedido", "taxa_novo"]], on="id_pedido", suffixes=("", "_ref"))
    assert np.allclose(joined.taxa_novo.fillna(-1), joined.taxa_novo_ref.fillna(-1))
    # each customer's first order has no history
    assert base.taxa_novo.isna().sum() >= 10000
    assert auc(base) == pytest.approx(0.5, abs=0.01)


def test_compact_keeps_rows_and_time_travel(tmp_path, data):
    store = Store(tmp_path)
    h = data["historico"].head(3000)
    store.create_group("h", h, "id_cliente")
    for i in range(0, 3000, 1000):
        store.ingest("h", h.iloc[i:i + 1000], target=("offline",))
    t = store.table("h")
    first = t.snapshots()[0].snapshot_id
    before = store.offline("h").sort_values(["id_cliente", "event_time"]).reset_index(drop=True)
    compact(t)
    after = store.offline("h").sort_values(["id_cliente", "event_time"]).reset_index(drop=True)
    assert len(store.table("h").inspect.files()) == 1
    pd.testing.assert_frame_equal(before, after)
    assert len(store.offline("h", snapshot_id=first)) == 1000


def test_create_request_passes_boto3_validation(data):
    sm = client("sagemaker")
    with Stubber(sm) as s:
        s.add_response("create_feature_group", {"FeatureGroupArn": "arn:aws:sagemaker:us-east-1:123456789012:x"})
        sm.create_feature_group(**create_request("fsdsa-clientes-01-01-00-00", data["clientes"], "id_cliente",
                                                 "bucket", "fs", "arn:aws:iam::123456789012:role/sm"))
        s.assert_no_pending_responses()


def test_deletes_only_prefixed_groups_on_every_page():
    sm = client("sagemaker")
    summary = lambda n: {"FeatureGroupName": n, "FeatureGroupArn": f"arn:{n}", "CreationTime": 0,
                         "FeatureGroupStatus": "Created"}
    with Stubber(sm) as s:
        s.add_response("list_feature_groups",
                       {"FeatureGroupSummaries": [summary("fsdsa-a"), summary("outro-fsdsa-b")], "NextToken": "p2"},
                       {"NameContains": "fsdsa-"})
        s.add_response("list_feature_groups", {"FeatureGroupSummaries": [summary("fsdsa-c")]},
                       {"NameContains": "fsdsa-", "NextToken": "p2"})
        assert run_groups(sm, "fsdsa-") == ["fsdsa-a", "fsdsa-c"]


def test_delete_with_offline_cleanup():
    sm, s3, glue = client("sagemaker"), client("s3"), client("glue")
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
        delete_groups(sm, s3, glue, ["fsdsa-a"], clean_offline=True)
        for st in (a, b, c):
            st.assert_no_pending_responses()


def test_record_as_strings_without_nulls():
    assert to_record({"id": "C1", "n": 3, "x": float("nan"), "y": None, "z": 0.25}) == [
        {"FeatureName": "id", "ValueAsString": "C1"}, {"FeatureName": "n", "ValueAsString": "3"},
        {"FeatureName": "z", "ValueAsString": "0.25"}]
