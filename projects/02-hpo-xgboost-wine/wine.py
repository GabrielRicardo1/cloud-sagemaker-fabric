"""Qualidade do vinho (UCI) com XGBoost e busca de hiperparâmetros.

O curso roda a busca no SageMaker (HyperparameterTuner, 28 jobs). Aqui a mesma
busca roda local com Optuna, que também é bayesiana (TPE), sobre o mesmo espaço.
O código de nuvem equivalente está em sagemaker_hpo.py.
"""
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

DADOS = Path(__file__).parent / "dados"
ATRIBUTOS = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
             "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol"]

# espaço de busca do curso (nomes do XGBoost do SageMaker)
ESPACO_CURSO = {
    "max_depth": (4, 7), "eta": (0.1, 0.4), "gamma": (0.0, 0.3), "min_child_weight": (1, 5),
    "subsample": (0.5, 1.0), "alpha": (0.0, 0.1), "lambda": (0.0, 0.1), "num_round": (100, 101),
}
# o que o tuner do curso devolveu como melhor job
MELHORES_CURSO = {"alpha": 0.008301872248817376, "eta": 0.167963131613249, "gamma": 0.05971914859245542,
                  "lambda": 0.01106648481998912, "max_depth": 7, "min_child_weight": 2, "num_round": 100,
                  "subsample": 0.9656861487728767}
# padrão do XGBoost 1.x do contêiner do SageMaker (base_score fixo em 0,5)
PADRAO = {"eta": 0.3, "max_depth": 6, "gamma": 0.0, "min_child_weight": 1, "subsample": 1.0,
          "alpha": 0.0, "lambda": 1.0, "num_round": 100}


def carregar():
    branco = pd.read_csv(DADOS / "winequality-white.csv", sep=";").assign(tipo="branco")
    tinto = pd.read_csv(DADOS / "winequality-red.csv", sep=";").assign(tipo="tinto")
    return pd.concat([branco, tinto], ignore_index=True)


def chave(df):
    """Identifica a linha pelos atributos e pelo tipo (sem a nota)."""
    return pd.util.hash_pandas_object(df[ATRIBUTOS + ["tipo"]], index=False)


def copias_em(base, outro):
    """Máscara das linhas de `outro` que têm uma cópia exata em `base`."""
    return chave(outro).isin(set(chave(base))).values


# ---------- o pipeline do curso ----------

def dividir_curso(df, semente=42):
    """70/15/15 sorteando linhas, como no curso."""
    treino, resto = train_test_split(df, test_size=0.3, random_state=semente)
    valid, teste = train_test_split(resto, test_size=0.5, random_state=semente)
    return treino, valid, teste


def preparar_curso(treino, *outros):
    """MinMax ajustado no treino e uma coluna por tipo, na mesma ordem de colunas do curso
    (o modelo salvo depende dela)."""
    escala = MinMaxScaler().fit(treino[ATRIBUTOS])
    saida = []
    for d in (treino, *outros):
        X = pd.DataFrame(escala.transform(d[ATRIBUTOS]), columns=ATRIBUTOS, index=d.index)
        X["wine_type_red"] = (d.tipo == "tinto").astype(int)
        X["wine_type_white"] = (d.tipo == "branco").astype(int)
        saida.append((X, d.quality))
    return saida


# ---------- o meu pipeline ----------

def X_y(df):
    """Árvore não precisa de escala; o tipo vira uma coluna 0/1."""
    X = df[ATRIBUTOS].copy()
    X["tinto"] = (df.tipo == "tinto").astype(int)
    return X, df.quality


def sem_duplicatas(df):
    return df.drop_duplicates(subset=ATRIBUTOS + ["tipo", "quality"]).reset_index(drop=True)


# ---------- modelo e métricas ----------

def modelo(p, semente=0):
    """XGBoost com os nomes de hiperparâmetro do SageMaker."""
    return xgb.XGBRegressor(
        objective="reg:squarederror", base_score=0.5, tree_method="hist",
        n_estimators=int(p["num_round"]), learning_rate=p["eta"], max_depth=int(p["max_depth"]),
        gamma=p["gamma"], min_child_weight=p["min_child_weight"], subsample=p["subsample"],
        reg_alpha=p["alpha"], reg_lambda=p["lambda"], random_state=semente, n_jobs=1,
    )


def metricas(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    r = np.clip(np.round(p), 3, 9)
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae": float(np.mean(np.abs(y - p))),
        "mse_arredondado": float(np.mean((y - r) ** 2)),
        "mae_arredondado": float(np.mean(np.abs(y - r))),
        "acerto_exato": float(np.mean(y == r)),
    }


def carregar_modelo_curso(caminho):
    """O xgboost-model do curso convertido para JSON (ver README)."""
    b = xgb.Booster()
    b.load_model(str(caminho))
    return b


# ---------- busca de hiperparâmetros ----------

def sugerir(trial, espaco=ESPACO_CURSO):
    p = {}
    for nome, (lo, hi) in espaco.items():
        if isinstance(lo, int) and isinstance(hi, int):
            p[nome] = trial.suggest_int(nome, lo, hi)
        else:
            p[nome] = trial.suggest_float(nome, lo, hi)
    return p


def buscar(X_tr, y_tr, X_va, y_va, n_trials=28, semente=0, espaco=ESPACO_CURSO):
    """Busca bayesiana (TPE) minimizando o RMSE de validação, como o tuner do curso
    (objective validation:rmse, 28 jobs)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial):
        m = modelo(sugerir(trial, espaco), semente).fit(X_tr, y_tr)
        return float(np.sqrt(np.mean((y_va - m.predict(X_va)) ** 2)))

    estudo = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=semente))
    inicio = time.perf_counter()
    estudo.optimize(objetivo, n_trials=n_trials)
    estudo.set_user_attr("segundos", time.perf_counter() - inicio)
    return estudo


def vies_da_busca(df, sementes=range(8), n_trials=28):
    """Roda a busca do curso (70/15/15 sorteando linhas) na base com e sem as linhas
    repetidas, para várias sementes, e guarda o que a busca escolheu e o erro que ela
    acredita ter (validação) contra o erro no teste."""
    linhas = []
    for base, dados in (("com repetidas", df), ("sem repetidas", sem_duplicatas(df))):
        for s in sementes:
            tr, va, te = dividir_curso(dados, semente=s)
            (Xtr, ytr), (Xva, yva), (Xte, yte) = [X_y(d) for d in (tr, va, te)]
            est = buscar(Xtr, ytr, Xva, yva, n_trials=n_trials, semente=s)
            p = modelo(est.best_params).fit(Xtr, ytr).predict(Xte)
            novas = ~copias_em(tr, te)
            linhas.append({
                "base": base, "semente": s, "max_depth": est.best_params["max_depth"],
                "min_child_weight": est.best_params["min_child_weight"], "eta": est.best_params["eta"],
                "rmse_validacao": est.best_value,
                "rmse_teste": metricas(yte, p)["rmse"],
                "rmse_teste_sem_copia": metricas(yte[novas], p[novas])["rmse"],
                "segundos": est.user_attrs["segundos"],
            })
    return pd.DataFrame(linhas)


def validacao_aninhada(df, n_dobras=5, repeticoes=2, n_trials=28, semente=0):
    """Erro fora da amostra de quatro jeitos de escolher o modelo, nas mesmas dobras:
    a média do treino, o XGBoost padrão, os hiperparâmetros que o curso achou e uma
    busca nova feita só com o treino de cada dobra (validação interna de 15%)."""
    X, y = X_y(df)
    linhas = []
    for r in range(repeticoes):
        kf = KFold(n_dobras, shuffle=True, random_state=semente + r)
        for k, (i_tr, i_te) in enumerate(kf.split(X)):
            Xtr, ytr, Xte, yte = X.iloc[i_tr], y.iloc[i_tr], X.iloc[i_te], y.iloc[i_te]
            prev = {"média do treino": np.full(len(yte), ytr.mean()),
                    "XGBoost padrão": modelo(PADRAO).fit(Xtr, ytr).predict(Xte),
                    "hiperparâmetros do curso": modelo(MELHORES_CURSO).fit(Xtr, ytr).predict(Xte)}
            a, b, c, d = train_test_split(Xtr, ytr, test_size=0.15, random_state=semente + k)
            est = buscar(a, c, b, d, n_trials=n_trials, semente=semente + 10 * r + k)
            prev["busca nova (28 tentativas)"] = modelo(est.best_params).fit(Xtr, ytr).predict(Xte)
            for nome, p in prev.items():
                linhas.append({"repeticao": r, "dobra": k, "modelo": nome, **metricas(yte, p)})
    return pd.DataFrame(linhas)
