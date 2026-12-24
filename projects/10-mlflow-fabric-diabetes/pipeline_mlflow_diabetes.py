"""Project 10: the Fabric ML pipeline running on my machine, with a local MLflow.

The course flow (parquet from Azure Open Datasets, 70/30 split, two models
logged to MLflow, pick the best one and deploy it) and the calculations I used
to test its conclusion.
"""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).parent
DATA_FILE = HERE / "data" / "diabetes.parquet"

# the single file in the mlsamples/diabetes folder of Azure Open Datasets (anonymous access)
URL = (
    "https://azureopendatastorage.blob.core.windows.net/mlsamples/diabetes/"
    "part-00000-tid-6082354649623433283-5a3d3599-0872-4a3e-a027-bddf5f6d57ca-1951182-c000.snappy.parquet"
)
# the same hash listed in mlsamples/diabetesManifest/manifest.json
SHA256 = "98f88e4ec183e3e6d020ec8ea418935c954abf333fbcfaa5ee1593c0f03a9edf"

FEATURES = ["AGE", "SEX", "BMI", "BP", "S1", "S2", "S3", "S4", "S5", "S6"]
TARGET = "Y"
EXPERIMENT = "dsacloudprojeto10"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(dest=DATA_FILE):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    urllib.request.urlretrieve(URL, tmp)
    if sha256(tmp) != SHA256:
        tmp.unlink()
        raise ValueError("the downloaded file does not match the SHA-256 in the manifest")
    tmp.replace(dest)
    return dest


def load(path=DATA_FILE):
    path = Path(path)
    if not path.exists():
        download(path)
    if sha256(path) != SHA256:
        raise ValueError(f"{path} is not the Azure Open Datasets parquet")
    return pd.read_parquet(path)


def split(df, seed=0):
    """The course split: 30% for test, random_state=0."""
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.30, random_state=seed)


def metrics(model, X_train, X_test, y_train, y_test):
    p_tr, p_te = model.predict(X_train), model.predict(X_test)
    return {
        "training_r2_score": r2_score(y_train, p_tr),
        "test_r2_score": r2_score(y_test, p_te),
        "test_rmse": mean_squared_error(y_test, p_te) ** 0.5,
    }


def setup_tracking(folder=None, experiment=EXPERIMENT, clean=False):
    """Local MLflow: SQLite database and artifacts in the same folder.

    By default it lives in the system temp folder: on Windows, the repository
    path plus what MLflow creates underneath goes over 260 characters.
    """
    import shutil
    import tempfile

    import mlflow

    folder = Path(folder or Path(tempfile.gettempdir()) / "mlflow-project10")
    if clean:
        shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(folder / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(folder / "artifacts").as_uri())
    return folder


def train_evaluate(model, name, data_split, experiment=EXPERIMENT):
    """The course function, with a signature and an input example in the saved model.

    Without a signature, Fabric's PREDICT does not accept the model. Returns the
    run id, the model URI and the metrics.
    """
    import mlflow
    from mlflow.models import infer_signature

    X_train, X_test, y_train, y_test = data_split
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        m = metrics(model, X_train, X_test, y_train, y_test)
        mlflow.log_param("estimator", name)
        mlflow.log_params({k: v for k, v in model.get_params().items() if v is not None})
        mlflow.log_metrics(m)
        info = mlflow.sklearn.log_model(
            model,
            name=name,
            signature=infer_signature(X_train, model.predict(X_train)),
            input_example=X_train.head(3),
            pip_requirements=requirements(),
            **trusted_types(model),
        )
    return run.info.run_id, info.model_uri, m


def requirements():
    """Explicit list: without it MLflow loads the model in a subprocess to
    infer the dependencies, which took minutes per model here."""
    from importlib.metadata import PackageNotFoundError, version

    reqs = [f"scikit-learn=={version('scikit-learn')}"]
    try:
        reqs.append(f"skops=={version('skops')}")
    except PackageNotFoundError:
        pass
    return reqs


def trusted_types(model):
    """Outside Databricks, MLflow 3 saves sklearn models with skops, which
    rejects the tree unless the Tree type is declared trusted. The model is
    ours, so I declare it. Older MLflow versions do not have the parameter."""
    import inspect

    import mlflow

    if "skops_trusted_types" not in inspect.signature(mlflow.sklearn.log_model).parameters:
        return {}
    if hasattr(model, "tree_") or hasattr(model, "estimators_"):
        return {"skops_trusted_types": ["sklearn.tree._tree.Tree"]}
    return {}


def runs(experiment=EXPERIMENT):
    import mlflow

    exp = mlflow.get_experiment_by_name(experiment)
    df = mlflow.search_runs([exp.experiment_id], order_by=["start_time DESC"])
    return df[["run_id", "params.estimator", "metrics.training_r2_score",
               "metrics.test_r2_score", "metrics.test_rmse", "start_time"]]


def best_run(experiment=EXPERIMENT, metric="test_r2_score"):
    import mlflow

    exp = mlflow.get_experiment_by_name(experiment)
    df = mlflow.search_runs([exp.experiment_id], order_by=[f"metrics.{metric} DESC"], max_results=1)
    return df.iloc[0]


def register(model_uri, registered_name):
    import mlflow

    return mlflow.register_model(model_uri, registered_name)


def score(df, registered_name, version):
    """Batch deployment: loads the registered version and returns the predictions."""
    import mlflow

    model = mlflow.pyfunc.load_model(f"models:/{registered_name}/{version}")
    return pd.Series(model.predict(df[FEATURES]), index=df.index, name="predictions")


# --- calculations to test the course conclusion ---

def course_tree(seed=None):
    return DecisionTreeRegressor(max_depth=5, random_state=seed)


def tree_r2_by_seed(df, seeds=range(100)):
    """The course does not fix the tree's random_state. With ties between columns,
    the shuffled order changes the chosen split and the test R²."""
    X_train, X_test, y_train, y_test = split(df)
    out = []
    for s in seeds:
        m = course_tree(s).fit(X_train, y_train)
        out.append(r2_score(y_test, m.predict(X_test)))
    return pd.Series(out, index=list(seeds), name="test_r2")


def repeated_splits(df, n=500):
    """Train and test R² over the first n seeds of the 70/30 split."""
    rows = []
    for s in range(n):
        X_train, X_test, y_train, y_test = split(df, seed=s)
        lin = LinearRegression().fit(X_train, y_train)
        tree = course_tree(0).fit(X_train, y_train)
        rows.append({
            "seed": s,
            "linear_train": r2_score(y_train, lin.predict(X_train)),
            "linear_test": r2_score(y_test, lin.predict(X_test)),
            "tree_train": r2_score(y_train, tree.predict(X_train)),
            "tree_test": r2_score(y_test, tree.predict(X_test)),
        })
    return pd.DataFrame(rows).set_index("seed")


def depth_curve(df, depths=(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, None), repeats=20):
    """Mean train and test R² of the tree in 5 x repeats cross-validation."""
    cv = RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=0)
    rows = []
    for d in depths:
        r = cross_validate(DecisionTreeRegressor(max_depth=d, random_state=0), df[FEATURES], df[TARGET],
                           cv=cv, scoring="r2", return_train_score=True)
        rows.append({"depth": d, "train": r["train_score"].mean(), "test": r["test_score"].mean()})
    return pd.DataFrame(rows)


def r2_cv(df, columns, model=None, repeats=20):
    cv = RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=0)
    r = cross_validate(model or LinearRegression(), df[list(columns)], df[TARGET], cv=cv,
                       scoring="r2", return_train_score=True)
    return {"train": r["train_score"].mean(), "test": r["test_score"].mean(), "test_sd": r["test_score"].std()}
