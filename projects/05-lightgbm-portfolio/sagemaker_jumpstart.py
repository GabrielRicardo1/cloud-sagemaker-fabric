"""The course flow on SageMaker: JumpStart LightGBM, AMT search, endpoint and evaluation.

Same API as the course (SageMaker SDK 2.x, `pip install "sagemaker>=2.200,<3"`). Not
executed: the course warns that the instances are not free and I do not use an AWS account.
What changes from the course notebook:

- bucket with the account id taken from STS, instead of hard-coded;
- validation in its own channel (the last 10,000 MNIST training images, which the course
  does not use), instead of the 20% the JumpStart script samples from the training data;
- search ranges with enough rounds: in the course, num_boost_round goes from 2 to 30, and
  the search can only find models smaller than the default of 500;
- the endpoint is deleted in a finally block, even if the evaluation breaks halfway.

    python sagemaker_jumpstart.py --data <folder with train/, validation/ and test/>
"""
import argparse
import json
from pathlib import Path

import boto3
import numpy as np

MODEL, VERSION = "lightgbm-classification-model", "2.1.6"
INSTANCE = "ml.m5.xlarge"

RANGES = {
    "learning_rate": ("continuous", 0.01, 0.3, "Logarithmic"),
    "num_boost_round": ("integer", 200, 3000),
    "num_leaves": ("integer", 15, 127),
    "feature_fraction": ("continuous", 0.3, 1.0, "Auto"),
    "bagging_fraction": ("continuous", 0.5, 1.0, "Auto"),
    "min_data_in_leaf": ("integer", 5, 100),
}

# local folder written by course_mnist.py --channels -> (SageMaker channel, S3 key prefix)
CHANNELS = {"train": ("training", "dados/treino"), "validation": ("validation", "dados/validacao")}


def sdk_ranges():
    from sagemaker.tuner import ContinuousParameter, IntegerParameter
    out = {}
    for name, (kind, lo, hi, *scaling) in RANGES.items():
        if kind == "integer":
            out[name] = IntegerParameter(lo, hi)
        else:
            out[name] = ContinuousParameter(lo, hi, scaling_type=scaling[0])
    return out


def run(data_folder, max_jobs=10, parallel_jobs=2):
    import sagemaker
    from sagemaker import hyperparameters, image_uris, model_uris, script_uris
    from sagemaker.estimator import Estimator
    from sagemaker.tuner import HyperparameterTuner
    from sagemaker.utils import name_from_base

    session = sagemaker.Session()
    role = sagemaker.get_execution_role()
    account = boto3.client("sts").get_caller_identity()["Account"]
    bucket = f"lightgbm-portfolio-{account}-{session.boto_region_name}"
    data_folder = Path(data_folder)

    channels = {}
    for folder, (channel, key_prefix) in CHANNELS.items():
        channels[channel] = session.upload_data(str(data_folder / folder), bucket=bucket, key_prefix=key_prefix)

    image = image_uris.retrieve(region=None, framework=None, model_id=MODEL, model_version=VERSION,
                                image_scope="training", instance_type=INSTANCE)
    source = script_uris.retrieve(model_id=MODEL, model_version=VERSION, script_scope="training")
    artifact = model_uris.retrieve(model_id=MODEL, model_version=VERSION, model_scope="training")
    hp = hyperparameters.retrieve_default(model_id=MODEL, model_version=VERSION)

    estimator = Estimator(role=role, image_uri=image, source_dir=source, model_uri=artifact,
                          entry_point="transfer_learning.py", instance_count=1,
                          instance_type=INSTANCE, max_run=3600, hyperparameters=hp,
                          output_path=f"s3://{bucket}/modelos")
    tuner = HyperparameterTuner(
        estimator, "multi_logloss", sdk_ranges(),
        [{"Name": "multi_logloss", "Regex": "val's multi_logloss: ([0-9\\.]+)"}],
        max_jobs=max_jobs, max_parallel_jobs=parallel_jobs, objective_type="Minimize",
        base_tuning_job_name=name_from_base("lgbm-portfolio"))
    tuner.fit(channels, logs=True)

    inference_image = image_uris.retrieve(region=None, framework=None, image_scope="inference",
                                          model_id=MODEL, model_version=VERSION, instance_type=INSTANCE)
    inference_source = script_uris.retrieve(model_id=MODEL, model_version=VERSION, script_scope="inference")
    predictor = tuner.deploy(initial_instance_count=1, instance_type=INSTANCE, entry_point="inference.py",
                             image_uri=inference_image, source_dir=inference_source,
                             endpoint_name=name_from_base("lgbm-portfolio"))
    try:
        test = np.loadtxt(data_folder / "test" / "data.csv", delimiter=",")
        y, X = test[:, 0].astype(int), test[:, 1:]
        rt = boto3.client("sagemaker-runtime")
        prob = []
        for i in range(0, len(X), 1500):
            body = "\n".join(",".join(map(repr, row)) for row in X[i:i + 1500])
            r = rt.invoke_endpoint(EndpointName=predictor.endpoint_name, ContentType="text/csv",
                                   Body=body.encode())
            prob.append(np.array(json.loads(r["Body"].read())["probabilities"]))
        predicted = np.concatenate(prob).argmax(axis=1)
        return {"accuracy": float((predicted == y).mean()), "job": tuner.best_training_job()}
    finally:
        predictor.delete_model()
        predictor.delete_endpoint()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    print(run(p.parse_args().data))
