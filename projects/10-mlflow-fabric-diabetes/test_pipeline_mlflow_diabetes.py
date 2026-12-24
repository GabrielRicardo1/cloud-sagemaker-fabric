import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

import pipeline_mlflow_diabetes as p


@pytest.fixture(scope="module")
def df():
    return p.load()


def test_parquet_matches_the_manifest(df):
    assert p.sha256(p.DATA_FILE) == p.SHA256
    assert df.shape == (442, 11)
    assert list(df.columns) == p.FEATURES + [p.TARGET]


def test_it_is_sklearn_diabetes_unscaled(df):
    sk = load_diabetes(scaled=False, as_frame=True).frame
    np.testing.assert_allclose(df.to_numpy(dtype=float), sk.to_numpy(dtype=float))


def test_no_duplicate_rows_or_zeros(df):
    assert not df.duplicated().any()
    assert not df[p.FEATURES].duplicated().any()
    assert (df > 0).all().all()


def test_course_split(df):
    X_train, X_test, y_train, y_test = p.split(df)
    assert len(X_train) == 309 and len(X_test) == 133
    assert not set(X_train.index) & set(X_test.index)


def test_linear_numbers_on_the_course_split(df):
    d = p.split(df)
    m = p.metrics(LinearRegression().fit(d[0], d[2]), *d)
    assert m["training_r2_score"] == pytest.approx(0.5539, abs=1e-4)
    assert m["test_r2_score"] == pytest.approx(0.3929, abs=1e-4)


def test_tree_without_seed_changes_result(df):
    r2 = p.tree_r2_by_seed(df, range(20))
    assert r2.max() - r2.min() > 0.02
    assert r2.max() < 0.2


def test_tree_never_beats_linear(df):
    r = p.repeated_splits(df, n=60)
    assert (r["linear_test"] > r["tree_test"]).all()
    assert (r["tree_train"] > r["linear_train"]).all()


def test_course_split_is_among_the_worst_for_linear(df):
    r = p.repeated_splits(df, n=200)
    assert (r["linear_test"] < r.loc[0, "linear_test"]).mean() < 0.1


def test_shallower_depth_is_better(df):
    c = p.depth_curve(df, (2, 5, None), repeats=3).set_index("depth", drop=False)
    test = c["test"].to_numpy()
    assert test[0] > test[1] > test[2]
    assert c["train"].iloc[-1] == pytest.approx(1.0)


def test_two_columns_almost_everything(df):
    all_cols = p.r2_cv(df, p.FEATURES, repeats=3)["test"]
    two = p.r2_cv(df, ["BMI", "S5"], repeats=3)["test"]
    assert two / all_cols > 0.88


def test_mlflow_pipeline_end_to_end(df, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from sklearn.tree import DecisionTreeRegressor

    monkeypatch.chdir(tmp_path)
    exp = "test-project10"
    folder = p.setup_tracking(tmp_path / "mlflow", exp)
    try:
        d = p.split(df)
        p.train_evaluate(LinearRegression(), "LinearRegression", d, exp)
        p.train_evaluate(DecisionTreeRegressor(max_depth=5, random_state=0), "DecisionTreeRegressor", d, exp)

        assert len(p.runs(exp)) == 2
        best = p.best_run(exp)
        assert best["params.estimator"] == "LinearRegression"

        models = mlflow.search_logged_models(experiment_ids=[mlflow.get_experiment_by_name(exp).experiment_id],
                                             output_format="list")
        uri = next(m.model_uri for m in models if m.source_run_id == best["run_id"])
        assert mlflow.models.get_model_info(uri).signature is not None

        v = p.register(uri, "diabetes-progressao")
        pred = p.score(d[1], "diabetes-progressao", v.version)
        expected = LinearRegression().fit(d[0], d[2]).predict(d[1])
        np.testing.assert_allclose(pred.to_numpy(), expected, rtol=1e-9)
        assert any((folder / "artifacts").rglob("MLmodel"))
        assert not (tmp_path / "mlruns").exists()
    finally:
        mlflow.set_tracking_uri(None)
