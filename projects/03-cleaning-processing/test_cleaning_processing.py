import ast
import json
from pathlib import Path

import boto3
import moto
import pandas as pd
import pytest

import aws_setup
import clean_data
import make_raw_data
import processing_job
import run_local

HERE = Path(__file__).parent


# cleaning

def test_cleaning_of_the_generated_data():
    cleaned, rep = clean_data.clean(make_raw_data.generate())
    assert rep["rows_in"] == 105
    assert rep["duplicates_removed"] == 5
    assert len(cleaned) == 100 and cleaned["id"].is_unique
    assert cleaned.isna().sum().sum() == 0
    # ids that are multiples of 15 have no age: 15, 30, 45, 60, 75, 90
    assert cleaned.loc[cleaned["idade_ausente"] == 1, "id"].tolist() == [15, 30, 45, 60, 75, 90]
    assert (cleaned.loc[cleaned["id"] % 10 == 0, "nome"] == "Desconhecido").all()
    assert clean_data.validate(cleaned) == []


def test_median_comes_from_the_deduplicated_data():
    df = pd.DataFrame({"id": [1, 2, 2, 2, 3], "nome": list("abbbc"),
                       "idade": [20, 80, 80, 80, None], "salario": [1, 2, 2, 2, 3]})
    cleaned, rep = clean_data.clean(df)
    assert rep["median_age"] == 50  # with the duplicates it would be 80
    assert cleaned.loc[cleaned["id"] == 3, "idade"].item() == 50


def test_repeated_id_with_different_values_stops_the_job():
    df = pd.DataFrame({"id": [1, 1], "nome": ["a", "a"], "idade": [30, 31], "salario": [1, 1]})
    with pytest.raises(ValueError, match="repeated ids"):
        clean_data.clean(df)


def test_missing_column():
    with pytest.raises(ValueError, match="missing columns"):
        clean_data.clean(pd.DataFrame({"id": [1]}))


def test_validation_flags_problems():
    df = pd.DataFrame({"id": [1, 1], "nome": ["a", None], "idade": [30, 200], "salario": [0.0, 1.0]})
    errors = clean_data.validate(df)
    assert len(errors) == 4


def test_container_script_runs_on_python_39():
    # the AWS sklearn 1.2-1 image uses Python 3.9: no newer syntax
    ast.parse((HERE / "clean_data.py").read_text(encoding="utf-8"), feature_version=(3, 9))


def test_versioned_raw_file_matches_the_generator():
    saved = pd.read_csv(HERE / "data" / "raw_data.csv")
    pd.testing.assert_frame_equal(saved, make_raw_data.generate(), check_dtype=False)


# job request and local run

def test_request_matches_the_script_paths():
    env = {"bucket": "b", "region": "sa-east-1", "role_arn": "arn:aws:iam::1:role/r"}
    p = processing_job.build_request("j", env)
    inputs = {e["InputName"]: e["S3Input"] for e in p["ProcessingInputs"]}
    assert inputs["dados"]["LocalPath"] == clean_data.INPUT_DIR
    assert p["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["LocalPath"] == clean_data.OUTPUT_DIR
    assert p["AppSpecification"]["ContainerEntrypoint"][1] == inputs["code"]["LocalPath"] + "/clean_data.py"
    assert p["AppSpecification"]["ImageUri"] == (
        "737474898029.dkr.ecr.sa-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3")


def test_region_without_image():
    with pytest.raises(ValueError):
        processing_job.sklearn_image("ap-east-9")


def test_local_run(tmp_path):
    folder, log = run_local.run(dest=tmp_path)
    rep = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert rep["rows_out"] == 100
    assert "105 rows read" in log
    assert len(pd.read_csv(folder / "cleaned_data.csv")) == 100


def test_local_run_fails_with_bad_data(tmp_path):
    bad = tmp_path / "input"
    bad.mkdir()
    pd.DataFrame({"id": [1, 2], "nome": ["a", "b"], "idade": [30, 30],
                  "salario": [-5, 10]}).to_csv(bad / "raw_data.csv", index=False)
    with pytest.raises(RuntimeError, match="validation failed"):
        run_local.run(dest=tmp_path / "output", source=bad)


def test_instance_price():
    assert processing_job.hourly_price("ml.t3.medium", "us-east-1") == pytest.approx(0.05)
    assert processing_job.hourly_price("ml.t3.medium", "sa-east-1") > 0.05


# AWS simulated with moto

@pytest.fixture
def aws(monkeypatch):
    for k, v in {"AWS_ACCESS_KEY_ID": "teste", "AWS_SECRET_ACCESS_KEY": "teste"}.items():
        monkeypatch.setenv(k, v)
    with moto.mock_aws():
        yield


@pytest.mark.parametrize("region", ["us-east-1", "sa-east-1"])
def test_environment_created_and_idempotent(aws, region):
    session = boto3.Session(region_name=region)
    env = aws_setup.ensure_environment(session, wait=0)
    assert env["new_bucket"] and env["new_role"]
    assert env["bucket"] == f"limpeza-processing-123456789012-{region}"

    again = aws_setup.ensure_environment(session, wait=0)
    assert not again["new_bucket"] and not again["new_role"]
    assert again["role_arn"] == env["role_arn"]

    iam = session.client("iam")
    pol = iam.get_role_policy(RoleName=aws_setup.ROLE_NAME, PolicyName="acesso-job-limpeza")
    resources = [s["Resource"] for s in pol["PolicyDocument"]["Statement"]]
    assert f"arn:aws:s3:::{env['bucket']}/*" in resources


def test_course_create_bucket_breaks_in_virginia(aws):
    # the course material always passes LocationConstraint; in us-east-1 the API rejects it
    s3 = boto3.client("s3", region_name="us-east-1")
    with pytest.raises(s3.exceptions.ClientError, match="InvalidLocationConstraint"):
        s3.create_bucket(Bucket="qualquer", CreateBucketConfiguration={"LocationConstraint": "us-east-1"})


def test_role_without_policy_is_fixed(aws):
    # simulates an earlier run that died right after create_role
    iam = boto3.client("iam", region_name="us-east-1")
    iam.create_role(RoleName=aws_setup.ROLE_NAME,
                    AssumeRolePolicyDocument=json.dumps(aws_setup.TRUST_POLICY))
    aws_setup.ensure_environment(boto3.Session(region_name="us-east-1"), wait=0)
    assert iam.list_role_policies(RoleName=aws_setup.ROLE_NAME)["PolicyNames"] == ["acesso-job-limpeza"]


def test_job_submitted_and_output_downloaded(aws, tmp_path):
    session = boto3.Session(region_name="sa-east-1")
    env = aws_setup.ensure_environment(session, wait=0)
    name = processing_job.submit(session, env, name="limpeza-teste")

    s3 = session.client("s3")
    keys = {o["Key"] for o in s3.list_objects_v2(Bucket=env["bucket"])["Contents"]}
    assert keys == {"dados/input/raw_data.csv", "codigo/limpeza-teste/clean_data.py"}

    desc = session.client("sagemaker").describe_processing_job(ProcessingJobName=name)
    assert desc["RoleArn"] == env["role_arn"]
    assert desc["AppSpecification"]["ImageUri"].startswith("737474898029.dkr.ecr.sa-east-1")
    assert [e["InputName"] for e in desc["ProcessingInputs"]] == ["dados", "code"]

    # moto does not run the container: the output is written by hand, as SageMaker would
    run_local.run(dest=tmp_path / "container")
    for file in ("cleaned_data.csv", "report.json"):
        s3.upload_file(str(tmp_path / "container" / file), env["bucket"], f"dados/output/{name}/{file}")
    processing_job.wait_and_download(session, env, name, tmp_path / "downloaded", interval=0)
    assert json.loads((tmp_path / "downloaded" / "report.json").read_text(encoding="utf-8"))["rows_out"] == 100
