"""The SageMaker JumpStart LightGBM training, redone on the local machine.

I read the script JumpStart runs (transfer_learning.py, classification package v2.2.0,
in the public bucket jumpstart-cache-prod-us-east-1). What it does, and what this module repeats:

- without a validation channel, it samples 20% of the training data with pandas.sample(random_state=200);
- it builds the LightGBM parameters from the hyperparameters (multiclass objective,
  multi_logloss metric) and trains with early stopping on the validation set;
- it uses the "pretrained model" as init_model only if it has a __models_info__.json
  saying it was already trained. The lightgbm-classification-model artifact is a 240-byte
  JSON with {"problem_type": "multi-class classification"}: training starts from scratch.
"""
import time

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# defaults of lightgbm-classification-model 2.1.6 (JumpStart specs), with the
# num_boost_round = 500 the course uses instead of the default 5000
DEFAULTS = {
    "num_boost_round": 500, "early_stopping_rounds": 30, "learning_rate": 0.009,
    "num_leaves": 67, "feature_fraction": 0.74, "bagging_fraction": 0.53, "bagging_freq": 5,
    "max_depth": 11, "min_data_in_leaf": 26, "max_delta_step": 0.0, "lambda_l1": 0.0,
    "lambda_l2": 0.0, "min_gain_to_split": 0.0, "max_bin": 255,
}

# HyperparameterTuner ranges in the course notebook
COURSE_SPACE = {
    "learning_rate": ("log", 1e-4, 1.0),
    "num_boost_round": ("int", 2, 30),
    "early_stopping_rounds": ("int", 2, 30),
    "num_leaves": ("int", 10, 50),
    "feature_fraction": ("float", 0.0, 1.0),
    "bagging_fraction": ("float", 0.0, 1.0),
    "bagging_freq": ("int", 1, 10),
    "max_depth": ("int", 5, 30),
    "min_data_in_leaf": ("int", 5, 50),
}

VALIDATION_FRACTION = 0.2
VALIDATION_SEED = 200


def split_like_jumpstart(X, y):
    """Same sampling as JumpStart's data_prep: 20% of the training data becomes validation."""
    df = pd.DataFrame(X)
    df.insert(0, "target", y)
    val = df.sample(frac=VALIDATION_FRACTION, random_state=VALIDATION_SEED)
    tr = df.drop(val.index)
    return (tr.iloc[:, 1:].to_numpy(), tr["target"].to_numpy(),
            val.iloc[:, 1:].to_numpy(), val["target"].to_numpy())


def lgb_params(hp, n_classes):
    p = {k: v for k, v in hp.items() if k not in ("num_boost_round", "early_stopping_rounds")}
    p.update(objective="multiclass", num_class=n_classes, metric="multi_logloss",
             boosting_type="gbdt", verbosity=-1, num_threads=0)
    return p


def train(hp, X_tr, y_tr, X_val, y_val):
    hp = {**DEFAULTS, **hp}
    start = time.time()
    ds_tr = lgb.Dataset(X_tr, y_tr)
    ds_val = lgb.Dataset(X_val, y_val, reference=ds_tr)
    model = lgb.train(
        lgb_params(hp, len(np.unique(y_tr))), ds_tr,
        num_boost_round=int(hp["num_boost_round"]),
        valid_sets=[ds_val], valid_names=["val"],
        callbacks=[lgb.early_stopping(int(hp["early_stopping_rounds"]), verbose=False)],
    )
    info = {
        "rounds": model.best_iteration or model.current_iteration(),
        "val_logloss": model.best_score["val"]["multi_logloss"],
        "seconds": round(time.time() - start, 1),
    }
    return model, info


def evaluate(model, X, y):
    prob = model.predict(X, num_iteration=model.best_iteration)
    pred = prob.argmax(axis=1)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro"),
        "f1_micro": f1_score(y, pred, average="micro"),
        "matrix": confusion_matrix(y, pred),
        "predicted": pred,
    }


def suggest(trial, space):
    hp = {}
    for name, (kind, lo, hi) in space.items():
        if kind == "log":
            hp[name] = trial.suggest_float(name, lo, hi, log=True)
        elif kind == "int":
            hp[name] = trial.suggest_int(name, lo, hi)
        else:
            # LightGBM rejects a fraction of 0; the minimum accepted is just above it
            hp[name] = trial.suggest_float(name, max(lo, 1e-3), hi)
    return hp


def search(X_tr, y_tr, X_val, y_val, space=COURSE_SPACE, trials=10, seed=0):
    """In place of SageMaker's AMT (Bayesian), an Optuna study (TPE) with the same ranges."""
    history = []

    def objective(trial):
        hp = suggest(trial, space)
        _, info = train(hp, X_tr, y_tr, X_val, y_val)
        history.append({**hp, **info})
        return info["val_logloss"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study.best_params, pd.DataFrame(history)
