import boto3
import numpy as np
import pytest
from botocore.stub import Stubber

import churn as c
from sagemaker_autopilot import automl_request, candidates, transform_request


@pytest.fixture(scope="module")
def df():
    return c.load()


def client():
    return boto3.client("sagemaker", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")


def test_course_data(df):
    check = c.check_data(df)
    assert check["rows"] == 5000
    assert check["churn"] == pytest.approx(0.4996)
    assert check["distinct phones"] == 4999
    assert check["states"] == 51 and check["area codes"] == 33
    assert check["states with more than one area code"] == 0


def test_split_matches_the_course(df):
    tr, te = c.course_split(df)
    assert (len(tr), len(te)) == (4000, 1000)
    assert not set(tr.index) & set(te.index)
    # the Autopilot report counts 2,004 False. and 1,996 True. in the training set
    assert (tr[c.TARGET] == "True.").sum() == 1996


def test_features_without_state_and_phone(df):
    x = c.features(df)
    assert "State" not in x and "Phone" not in x
    assert set(x["Int'l Plan"].unique()) <= {0.0, 1.0}
    assert x.shape[1] == 18


def test_hyperparameter_translation():
    m = c.xgb_with({"num_round": 100, "eta": 0.1, "lambda": 1.0, "alpha": 0.0, "max_depth": 3})
    p = m.get_params()
    assert (p["n_estimators"], p["learning_rate"], p["reg_lambda"], p["max_depth"]) == (100, 0.1, 1.0, 3)


def test_search_stays_within_autopilot_ranges(df):
    tr, _ = c.course_split(df)
    study = c.search(c.features(tr).head(400), c.labels(tr)[:400], n=3)
    for t in study.trials:
        for name, (lo, hi, _) in c.AUTOPILOT_RANGES.items():
            assert lo <= t.params[name] <= hi


def test_metrics_by_hand():
    y, p = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])
    m = c.metrics(y, p)
    assert m["accuracy"] == m["precision"] == m["recall"] == m["f1"] == 0.5


def test_automl_request_is_valid_with_explicit_f1():
    sm = client()
    request = automl_request("automl-churn-1", "b", "p", "arn:aws:iam::123456789012:role/sm")
    assert request["AutoMLJobObjective"] == {"MetricName": "F1"}
    assert request["AutoMLJobConfig"]["CompletionCriteria"]["MaxAutoMLJobRuntimeInSeconds"] == 3600
    with Stubber(sm) as s:
        s.add_response("create_auto_ml_job", {"AutoMLJobArn": "arn:aws:sagemaker:us-east-1:123456789012:automl-job/x"})
        sm.create_auto_ml_job(**request)


def test_candidates_read_from_every_page():
    sm = client()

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
        tab = candidates(sm, "j")
    assert len(tab) == 20
    assert tab.iloc[0]["candidate"] == "c19"
    assert tab.iloc[0]["algorithm"] == "sagemaker-xgboost:1.3-1"


def test_transform_request_is_valid():
    sm = client()
    with Stubber(sm) as s:
        s.add_response("create_transform_job", {"TransformJobArn": "arn:aws:sagemaker:us-east-1:123456789012:t/x"})
        sm.create_transform_job(**transform_request("t", "m", "s3://b/teste", "s3://b/prev"))
