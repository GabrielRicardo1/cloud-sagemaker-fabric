"""Wine quality (UCI) with XGBoost and a hyperparameter search.

The course runs the search on SageMaker (HyperparameterTuner, 28 jobs). Here the same
search runs locally with Optuna, which is also Bayesian (TPE), over the same space.
The equivalent cloud code is in sagemaker_hpo.py.
"""
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

DATA_DIR = Path(__file__).parent / "data"
FEATURES = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
            "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol"]

# the course's search space (SageMaker XGBoost names)
COURSE_SPACE = {
    "max_depth": (4, 7), "eta": (0.1, 0.4), "gamma": (0.0, 0.3), "min_child_weight": (1, 5),
    "subsample": (0.5, 1.0), "alpha": (0.0, 0.1), "lambda": (0.0, 0.1), "num_round": (100, 101),
}
# what the course's tuner returned as the best job
COURSE_BEST = {"alpha": 0.008301872248817376, "eta": 0.167963131613249, "gamma": 0.05971914859245542,
               "lambda": 0.01106648481998912, "max_depth": 7, "min_child_weight": 2, "num_round": 100,
               "subsample": 0.9656861487728767}
# defaults of XGBoost 1.x in the SageMaker container (base_score fixed at 0.5)
DEFAULT = {"eta": 0.3, "max_depth": 6, "gamma": 0.0, "min_child_weight": 1, "subsample": 1.0,
           "alpha": 0.0, "lambda": 1.0, "num_round": 100}


def load():
    white = pd.read_csv(DATA_DIR / "winequality-white.csv", sep=";").assign(wine_type="white")
    red = pd.read_csv(DATA_DIR / "winequality-red.csv", sep=";").assign(wine_type="red")
    return pd.concat([white, red], ignore_index=True)


def row_key(df):
    """Identifies a row by its features and wine type (without the quality score)."""
    return pd.util.hash_pandas_object(df[FEATURES + ["wine_type"]], index=False)


def copies_in(base, other):
    """Mask of the rows of `other` that have an exact copy in `base`."""
    return row_key(other).isin(set(row_key(base))).values


# ---------- the course's pipeline ----------

def split_like_course(df, seed=42):
    """70/15/15 with random rows, as in the course."""
    train, rest = train_test_split(df, test_size=0.3, random_state=seed)
    valid, test = train_test_split(rest, test_size=0.5, random_state=seed)
    return train, valid, test


def prepare_like_course(train, *others):
    """MinMax fitted on the training set and one column per wine type, in the course's column
    order (the saved model depends on it)."""
    scaler = MinMaxScaler().fit(train[FEATURES])
    out = []
    for d in (train, *others):
        X = pd.DataFrame(scaler.transform(d[FEATURES]), columns=FEATURES, index=d.index)
        X["wine_type_red"] = (d.wine_type == "red").astype(int)
        X["wine_type_white"] = (d.wine_type == "white").astype(int)
        out.append((X, d.quality))
    return out


# ---------- my pipeline ----------

def X_y(df):
    """Trees do not need scaling; the wine type becomes a 0/1 column."""
    X = df[FEATURES].copy()
    X["red"] = (df.wine_type == "red").astype(int)
    return X, df.quality


def drop_repeated(df):
    return df.drop_duplicates(subset=FEATURES + ["wine_type", "quality"]).reset_index(drop=True)


# ---------- model and metrics ----------

def model(p, seed=0):
    """XGBoost with SageMaker's hyperparameter names."""
    return xgb.XGBRegressor(
        objective="reg:squarederror", base_score=0.5, tree_method="hist",
        n_estimators=int(p["num_round"]), learning_rate=p["eta"], max_depth=int(p["max_depth"]),
        gamma=p["gamma"], min_child_weight=p["min_child_weight"], subsample=p["subsample"],
        reg_alpha=p["alpha"], reg_lambda=p["lambda"], random_state=seed, n_jobs=1,
    )


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    r = np.clip(np.round(p), 3, 9)
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae": float(np.mean(np.abs(y - p))),
        "mse_rounded": float(np.mean((y - r) ** 2)),
        "mae_rounded": float(np.mean(np.abs(y - r))),
        "exact_match": float(np.mean(y == r)),
    }


def load_course_model(path):
    """The course's xgboost-model converted to JSON (see README)."""
    b = xgb.Booster()
    b.load_model(str(path))
    return b


# ---------- hyperparameter search ----------

def suggest(trial, space=COURSE_SPACE):
    p = {}
    for name, (lo, hi) in space.items():
        if isinstance(lo, int) and isinstance(hi, int):
            p[name] = trial.suggest_int(name, lo, hi)
        else:
            p[name] = trial.suggest_float(name, lo, hi)
    return p


def search(X_tr, y_tr, X_va, y_va, n_trials=28, seed=0, space=COURSE_SPACE):
    """Bayesian search (TPE) minimizing the validation RMSE, like the course's tuner
    (objective validation:rmse, 28 jobs)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        m = model(suggest(trial, space), seed).fit(X_tr, y_tr)
        return float(np.sqrt(np.mean((y_va - m.predict(X_va)) ** 2)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    start = time.perf_counter()
    study.optimize(objective, n_trials=n_trials)
    study.set_user_attr("seconds", time.perf_counter() - start)
    return study


def search_bias(df, seeds=range(8), n_trials=28):
    """Runs the course's search (70/15/15 with random rows) on the data with and without the
    repeated rows, for several seeds, and records what the search picked and the error it
    believes it has (validation) against the test error."""
    rows = []
    # the base names are chart labels, so they stay in Portuguese
    for base, data in (("com repetidas", df), ("sem repetidas", drop_repeated(df))):
        for s in seeds:
            tr, va, te = split_like_course(data, seed=s)
            (Xtr, ytr), (Xva, yva), (Xte, yte) = [X_y(d) for d in (tr, va, te)]
            st = search(Xtr, ytr, Xva, yva, n_trials=n_trials, seed=s)
            p = model(st.best_params).fit(Xtr, ytr).predict(Xte)
            new = ~copies_in(tr, te)
            rows.append({
                "base": base, "seed": s, "max_depth": st.best_params["max_depth"],
                "min_child_weight": st.best_params["min_child_weight"], "eta": st.best_params["eta"],
                "rmse_validation": st.best_value,
                "rmse_test": metrics(yte, p)["rmse"],
                "rmse_test_no_copy": metrics(yte[new], p[new])["rmse"],
                "seconds": st.user_attrs["seconds"],
            })
    return pd.DataFrame(rows)


def nested_validation(df, n_folds=5, repeats=2, n_trials=28, seed=0):
    """Out-of-sample error of four ways to choose the model, on the same folds: the training
    mean, the default XGBoost, the hyperparameters the course found, and a new search run only
    on each fold's training set (15% inner validation)."""
    X, y = X_y(df)
    rows = []
    for r in range(repeats):
        kf = KFold(n_folds, shuffle=True, random_state=seed + r)
        for k, (i_tr, i_te) in enumerate(kf.split(X)):
            Xtr, ytr, Xte, yte = X.iloc[i_tr], y.iloc[i_tr], X.iloc[i_te], y.iloc[i_te]
            # the model names are chart labels, so they stay in Portuguese
            preds = {"média do treino": np.full(len(yte), ytr.mean()),
                     "XGBoost padrão": model(DEFAULT).fit(Xtr, ytr).predict(Xte),
                     "hiperparâmetros do curso": model(COURSE_BEST).fit(Xtr, ytr).predict(Xte)}
            a, b, c, d = train_test_split(Xtr, ytr, test_size=0.15, random_state=seed + k)
            st = search(a, c, b, d, n_trials=n_trials, seed=seed + 10 * r + k)
            preds["busca nova (28 tentativas)"] = model(st.best_params).fit(Xtr, ytr).predict(Xte)
            for name, p in preds.items():
                rows.append({"repeat": r, "fold": k, "model": name, **metrics(yte, p)})
    return pd.DataFrame(rows)
