import urllib.error

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

import course_mnist as cm
import lightgbm_jumpstart as lj
import portfolio_returns as pr


@pytest.fixture(scope="module")
def mnist():
    try:
        return cm.load()
    except (urllib.error.URLError, TimeoutError) as e:
        pytest.skip(f"no access to the MNIST mirror: {e}")


# the course data is MNIST

def test_course_test_set_is_the_mnist_test_set(mnist):
    _, _, _, y_te = mnist
    assert np.bincount(y_te).tolist() == cm.MNIST_TEST_CLASSES


def test_rebuilt_csv_matches_the_course_file(mnist, tmp_path):
    _, _, X_te, y_te = mnist
    assert cm.write_csv(X_te, y_te, tmp_path / "data.csv") == cm.COURSE_CSV["test"]


def test_pixels_are_multiples_of_1_256(mnist):
    X_tr, *_ = mnist
    assert X_tr.max() == 255 / 256
    assert np.array_equal(X_tr * 256, np.round(X_tr * 256))


def test_training_leftover(mnist):
    X, y = cm.load_leftover()
    assert X.shape == (10_000, 784) and len(y) == 10_000


# training as in JumpStart

def test_split_matches_jumpstart():
    X = np.arange(1000 * 3).reshape(1000, 3).astype(float)
    y = np.arange(1000) % 10
    a, b, c, d = lj.split_like_jumpstart(X, y)
    assert len(b) == 800 and len(d) == 200
    # fixed sampling: repeating gives the same rows, and train and validation do not mix
    assert np.array_equal(lj.split_like_jumpstart(X, y)[2], c)
    assert not set(a[:, 0]) & set(c[:, 0])


def test_params_come_out_as_in_the_script():
    p = lj.lgb_params(lj.DEFAULTS, 10)
    assert p["objective"] == "multiclass" and p["num_class"] == 10
    assert p["metric"] == "multi_logloss"
    assert "num_boost_round" not in p and "early_stopping_rounds" not in p


def test_zero_fraction_is_not_sampled():
    import optuna
    t = optuna.trial.FixedTrial({"feature_fraction": 1e-3, "bagging_fraction": 0.5})
    hp = lj.suggest(t, {k: lj.COURSE_SPACE[k] for k in ("feature_fraction", "bagging_fraction")})
    assert hp["feature_fraction"] > 0


def test_small_training_and_f1_micro_equals_accuracy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 6))
    y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0).astype(int)
    a, b, c, d = lj.split_like_jumpstart(X, y)
    model, info = lj.train({"num_boost_round": 60, "learning_rate": 0.1}, a, b, c, d)
    ev = lj.evaluate(model, c, d)
    assert ev["accuracy"] > 0.8
    # in classification with one label per row, micro F1 is the accuracy
    assert ev["f1_micro"] == pytest.approx(ev["accuracy"])
    assert info["rounds"] <= 60


# portfolio return with real data

@pytest.fixture(scope="module")
def returns():
    return pr.load_returns()


def test_returns_base(returns):
    X, y = returns
    assert X.shape[1] == 58
    assert X.notna().all().all() and y.notna().all()
    assert (y < 0).mean() > 0.45  # the Ibovespa falls on half of the days


def test_known_portfolio_is_arithmetic(returns):
    X, _ = returns
    w, y = pr.known_portfolio(X)
    assert w.sum() == pytest.approx(1)
    m = LinearRegression().fit(X, y)
    assert np.allclose(m.coef_, w, atol=1e-10)


def test_tree_does_not_go_beyond_what_it_saw(returns):
    X, _ = returns
    _, y = pr.known_portfolio(X)
    pred = pr.predict_fixed(pr.lgbm(), X, y)
    tr = y.index < pr.CUTOFF
    assert pred.max() <= y[tr].max() + 1e-9 and pred.min() >= y[tr].min() - 1e-9


def test_ibov_linear_beats_the_tree(returns):
    X, y = returns
    lin = pr.metrics(pr.predict_fixed(LinearRegression(), X, y), y)
    tree = pr.metrics(pr.predict_fixed(pr.lgbm(), X, y), y)
    rolling = pr.metrics(pr.predict_rolling(X, y), y)
    assert rolling["rmse"] < lin["rmse"] < tree["rmse"]


def test_days_out_of_range(returns):
    _, y = returns
    out, (lo, hi) = pr.out_of_range(y)
    assert len(out) == 10
    assert lo == pytest.approx(y[y.index < pr.CUTOFF].min())
