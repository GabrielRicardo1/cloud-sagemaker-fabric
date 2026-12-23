"""O treino do LightGBM do SageMaker JumpStart, refeito na máquina.

Li o script que o JumpStart roda (transfer_learning.py, pacote de classificação v2.2.0,
no bucket público jumpstart-cache-prod-us-east-1). O que ele faz, e que este módulo repete:

- sem canal de validação, sorteia 20% do treino com pandas.sample(random_state=200);
- monta os parâmetros do LightGBM a partir dos hiperparâmetros (objetivo multiclass,
  métrica multi_logloss) e treina com parada antecipada olhando a validação;
- usa o "modelo pré-treinado" como init_model só se ele tiver um __models_info__.json
  dizendo que já foi treinado. O artefato do lightgbm-classification-model é um JSON de
  240 bytes com {"problem_type": "multi-class classification"}: o treino começa do zero.
"""
import time

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# padrão do lightgbm-classification-model 2.1.6 (specs do JumpStart), com o
# num_boost_round = 500 que o curso coloca no lugar dos 5000 do padrão
PADRAO = {
    "num_boost_round": 500, "early_stopping_rounds": 30, "learning_rate": 0.009,
    "num_leaves": 67, "feature_fraction": 0.74, "bagging_fraction": 0.53, "bagging_freq": 5,
    "max_depth": 11, "min_data_in_leaf": 26, "max_delta_step": 0.0, "lambda_l1": 0.0,
    "lambda_l2": 0.0, "min_gain_to_split": 0.0, "max_bin": 255,
}

# faixas do HyperparameterTuner no notebook do curso
ESPACO_CURSO = {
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

FRACAO_VALIDACAO = 0.2
SEMENTE_VALIDACAO = 200


def dividir_como_jumpstart(X, y):
    """Mesmo sorteio do data_prep do JumpStart: 20% do treino vira validação."""
    df = pd.DataFrame(X)
    df.insert(0, "alvo", y)
    val = df.sample(frac=FRACAO_VALIDACAO, random_state=SEMENTE_VALIDACAO)
    tr = df.drop(val.index)
    return (tr.iloc[:, 1:].to_numpy(), tr["alvo"].to_numpy(),
            val.iloc[:, 1:].to_numpy(), val["alvo"].to_numpy())


def parametros(hp, n_classes):
    p = {k: v for k, v in hp.items() if k not in ("num_boost_round", "early_stopping_rounds")}
    p.update(objective="multiclass", num_class=n_classes, metric="multi_logloss",
             boosting_type="gbdt", verbosity=-1, num_threads=0)
    return p


def treinar(hp, X_tr, y_tr, X_val, y_val):
    hp = {**PADRAO, **hp}
    inicio = time.time()
    ds_tr = lgb.Dataset(X_tr, y_tr)
    ds_val = lgb.Dataset(X_val, y_val, reference=ds_tr)
    modelo = lgb.train(
        parametros(hp, len(np.unique(y_tr))), ds_tr,
        num_boost_round=int(hp["num_boost_round"]),
        valid_sets=[ds_val], valid_names=["val"],
        callbacks=[lgb.early_stopping(int(hp["early_stopping_rounds"]), verbose=False)],
    )
    info = {
        "rodadas": modelo.best_iteration or modelo.current_iteration(),
        "logloss_val": modelo.best_score["val"]["multi_logloss"],
        "segundos": round(time.time() - inicio, 1),
    }
    return modelo, info


def avaliar(modelo, X, y):
    prob = modelo.predict(X, num_iteration=modelo.best_iteration)
    prev = prob.argmax(axis=1)
    return {
        "acuracia": accuracy_score(y, prev),
        "f1_macro": f1_score(y, prev, average="macro"),
        "f1_micro": f1_score(y, prev, average="micro"),
        "matriz": confusion_matrix(y, prev),
        "previsto": prev,
    }


def sugerir(trial, espaco):
    hp = {}
    for nome, (tipo, lo, hi) in espaco.items():
        if tipo == "log":
            hp[nome] = trial.suggest_float(nome, lo, hi, log=True)
        elif tipo == "int":
            hp[nome] = trial.suggest_int(nome, lo, hi)
        else:
            # o LightGBM recusa fração 0; o mínimo aceito fica logo acima
            hp[nome] = trial.suggest_float(nome, max(lo, 1e-3), hi)
    return hp


def buscar(X_tr, y_tr, X_val, y_val, espaco=ESPACO_CURSO, tentativas=10, semente=0):
    """No lugar do AMT do SageMaker (bayesiano), um estudo do Optuna (TPE) com as mesmas faixas."""
    historico = []

    def objetivo(trial):
        hp = sugerir(trial, espaco)
        _, info = treinar(hp, X_tr, y_tr, X_val, y_val)
        historico.append({**hp, **info})
        return info["logloss_val"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudo = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=semente))
    estudo.optimize(objetivo, n_trials=tentativas)
    return estudo.best_params, pd.DataFrame(historico)
