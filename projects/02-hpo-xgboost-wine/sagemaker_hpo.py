"""The same hyperparameter search on SageMaker, for anyone with an AWS account.

Not executed: the project runs locally (wine.py + notebook) and I do not use an AWS
account. The flow is the course's (SageMaker SDK 2.x, built-in XGBoost,
HyperparameterTuner), with four changes:

- repeated rows are dropped before the split (in the course, 26% of the test set has a copy in training);
- the CSV has no header and the score in the first column, which is the format the
  built-in XGBoost expects for text/csv;
- no MinMaxScaler (trees do not need it) and a single column for the wine type;
- training on a Spot instance and a serverless endpoint, which only charges when it is called.

    pip install -r requirements-cloud.txt
    python sagemaker_hpo.py --bucket my-bucket --role arn:aws:iam::123456789012:role/SageMakerRole
"""
import argparse
import io

from sklearn.model_selection import train_test_split

import wine

# the course's ranges, in SageMaker XGBoost names (num_round stays fixed at 100)
RANGES = {k: v for k, v in wine.COURSE_SPACE.items() if k != "num_round"}


def to_sagemaker_csv(df):
    """Score in the first column, features after it, no header and no index."""
    X, y = wine.X_y(df)
    buf = io.StringIO()
    X.insert(0, "quality", y)
    X.to_csv(buf, header=False, index=False)
    return buf.getvalue()


def split(df, seed=42):
    """Without the repeated rows; 70% training, 15% validation (used by the tuner) and 15% test."""
    clean = wine.drop_repeated(df)
    train, rest = train_test_split(clean, test_size=0.3, random_state=seed)
    valid, test = train_test_split(rest, test_size=0.5, random_state=seed)
    return train, valid, test


def upload(session, bucket, prefix, parts):
    """Writes each part to s3://bucket/prefix/<name>.csv and returns the paths."""
    paths = {}
    for name, df in parts.items():
        key = f"{prefix}/{name}.csv"
        session.boto_session.client("s3").put_object(Bucket=bucket, Key=key, Body=to_sagemaker_csv(df))
        paths[name] = f"s3://{bucket}/{key}"
    return paths


def make_tuner(session, role, bucket, prefix, max_jobs=28, parallel=4):
    from sagemaker.estimator import Estimator
    from sagemaker.image_uris import retrieve
    from sagemaker.tuner import ContinuousParameter, HyperparameterTuner, IntegerParameter

    estimator = Estimator(
        image_uri=retrieve("xgboost", region=session.boto_region_name, version="1.7-1"),
        role=role,
        instance_count=1,
        instance_type="ml.m5.xlarge",
        output_path=f"s3://{bucket}/{prefix}/saida",
        sagemaker_session=session,
        use_spot_instances=True,  # the Spot discount only shows up on the bill (see project 1)
        max_run=900,
        max_wait=1800,
    )
    estimator.set_hyperparameters(objective="reg:squarederror", num_round=100, eval_metric="rmse")
    ranges = {name: (IntegerParameter if isinstance(lo, int) and isinstance(hi, int) else ContinuousParameter)(lo, hi)
              for name, (lo, hi) in RANGES.items()}
    return HyperparameterTuner(
        estimator=estimator,
        objective_metric_name="validation:rmse",
        objective_type="Minimize",
        hyperparameter_ranges=ranges,
        strategy="Bayesian",
        max_jobs=max_jobs,
        max_parallel_jobs=parallel,
    )


def deploy(estimator):
    """Serverless endpoint: no running instance, charged per request and duration."""
    from sagemaker.serializers import CSVSerializer
    from sagemaker.serverless import ServerlessInferenceConfig

    return estimator.deploy(
        serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=2),
        serializer=CSVSerializer(),
    )


def main():
    import sagemaker
    from sagemaker.inputs import TrainingInput

    ap = argparse.ArgumentParser(description="Hyperparameter search for the wine XGBoost on SageMaker.")
    ap.add_argument("--bucket", help="S3 bucket (default: the session's default bucket)")
    ap.add_argument("--role", help="IAM role ARN (inside Studio it comes from the execution role)")
    ap.add_argument("--prefix", default="vinho-hpo", help="S3 prefix for data and output")
    ap.add_argument("--deploy", action="store_true", help="deploy the best model, score the test set, delete the endpoint")
    args = ap.parse_args()

    session = sagemaker.Session()
    bucket = args.bucket or session.default_bucket()
    role = args.role or sagemaker.get_execution_role()  # inside Studio the role comes by itself

    train, valid, test = split(wine.load())
    # the part names become the S3 object names (treino.csv, valid.csv), kept as they were
    s3 = upload(session, bucket, args.prefix, {"treino": train, "valid": valid})

    tuner = make_tuner(session, role, bucket, args.prefix)
    tuner.fit({"train": TrainingInput(s3["treino"], content_type="text/csv"),
               "validation": TrainingInput(s3["valid"], content_type="text/csv")})
    print("best job:", tuner.best_training_job())

    if args.deploy:
        predictor = deploy(tuner.best_estimator())
        try:
            X, y = wine.X_y(test)
            response = predictor.predict(X.values).decode()
            predicted = [float(v) for v in response.replace(",", "\n").split()]
            print(wine.metrics(y, predicted))
        finally:
            predictor.delete_endpoint()  # leave nothing running up charges


if __name__ == "__main__":
    main()
