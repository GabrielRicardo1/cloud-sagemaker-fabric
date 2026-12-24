"""Churn do curso: leitura, divisão igual à do notebook, modelos e a busca no espaço do Autopilot."""
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy import sparse

ARQUIVO = Path(__file__).parent / "dados" / "churn.csv.gz"
ALVO = "Churn?"
PLANOS = ["Int'l Plan", "VMail Plan"]

# saída do notebook do curso (Projeto6.ipynb)
CURSO = {"acurácia": 0.932, "precisão": 0.9205426356589147, "recall": 0.9462151394422311, "f1": 0.9332023575638507,
         "f1 de validação": 0.9273099899291992}
CURSO_MINUTOS = {"Starting": 0.3, "AnalyzingData": 5.3, "FeatureEngineering": 8.3, "ModelTuning": 12.3,
                 "MergingAutoMLTaskReports": 7.7}  # 205 linhas do laço de status, uma a cada 10 s

# faixas que o Autopilot recomendou para o XGBoost (notebook de candidatos gerado pelo job)
FAIXAS_AUTOPILOT = {
    "num_round": (64, 1024, True),
    "max_depth": (2, 8, True),
    "eta": (1e-3, 1.0, True),
    "gamma": (1e-6, 64.0, True),
    "min_child_weight": (1e-6, 32.0, True),
    "subsample": (0.5, 1.0, False),
    "colsample_bytree": (0.3, 1.0, False),
    "lambda": (1e-6, 2.0, True),
    "alpha": (1e-6, 2.0, True),
}
NOMES_XGB = {"num_round": "n_estimators", "eta": "learning_rate", "lambda": "reg_lambda", "alpha": "reg_alpha"}

# Price List API, us-east-1 (o curso rodou em us-east-2)
PRECO_HORA = {"Host:ml.m5.2xlarge": 0.461, "Train:ml.m5.12xlarge": 2.765, "Tsform:ml.m5.4xlarge": 0.922,
              "Tsform:ml.m5.large": 0.115}


def carregar(arquivo=ARQUIVO):
    return pd.read_csv(arquivo)


def dividir_curso(df):
    """80/20 com random_state=200, como no notebook."""
    treino = df.sample(frac=0.8, random_state=200)
    return treino, df.drop(treino.index)


def rotulo(df):
    return (df[ALVO] == "True.").astype(int).to_numpy()


def atributos(df, area=True):
    """Colunas numéricas e os dois planos em 0/1. Estado e telefone ficam de fora."""
    cols = [c for c in df.select_dtypes("number").columns if area or c != "Area Code"]
    x = df[cols].astype(float).copy()
    for c in PLANOS:
        x[c] = (df[c] == "yes").astype(float)
    return x


def conferir(df):
    est_area = df.groupby("State")["Area Code"].nunique()
    pares = [("Day Mins", "Day Charge"), ("Eve Mins", "Eve Charge"), ("Night Mins", "Night Charge"),
             ("Intl Mins", "Intl Charge")]
    return {
        "linhas": len(df),
        "churn": round(float((df[ALVO] == "True.").mean()), 4),
        "telefones distintos": int(df.Phone.nunique()),
        "estados": int(df.State.nunique()),
        "códigos de área": int(df["Area Code"].nunique()),
        "estados com mais de um código de área": int((est_area > 1).sum()),
        **{f"correlação {a} x {b}": round(float(df[a].corr(df[b])), 2) for a, b in pares},
    }


def metricas(y, pred, prob=None):
    m = {"acurácia": accuracy_score(y, pred), "precisão": precision_score(y, pred), "recall": recall_score(y, pred),
         "f1": f1_score(y, pred)}
    if prob is not None:
        m["auc"] = roc_auc_score(y, prob)
    return m


def xgb_padrao(semente=0):
    return xgb.XGBClassifier(n_jobs=1, random_state=semente, tree_method="hist")


def logistica():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def sugerir(trial):
    p = {}
    for nome, (lo, hi, log) in FAIXAS_AUTOPILOT.items():
        if nome in ("num_round", "max_depth"):
            p[nome] = trial.suggest_int(nome, lo, hi, log=log)
        else:
            p[nome] = trial.suggest_float(nome, lo, hi, log=log)
    return p


def xgb_com(p, semente=0):
    return xgb.XGBClassifier(**{NOMES_XGB.get(k, k): v for k, v in p.items()}, n_jobs=1, random_state=semente,
                             tree_method="hist")


def buscar(X, y, n=20, semente=0):
    """O que o Autopilot faz no XGBoost: busca bayesiana, F1 médio em 5 dobras."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = StratifiedKFold(5, shuffle=True, random_state=semente)

    def objetivo(trial):
        return cross_val_score(xgb_com(sugerir(trial)), X, y, cv=cv, scoring="f1").mean()

    estudo = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=semente))
    inicio = time.perf_counter()
    estudo.optimize(objetivo, n_trials=n)
    estudo.set_user_attr("segundos", time.perf_counter() - inicio)
    return estudo


def comparar_cv(modelos, X, y, repeticoes=5, semente=0):
    """F1 de cada modelo nas mesmas dobras (5 dobras x repetições)."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeticoes, random_state=semente)
    return pd.DataFrame({nome: cross_val_score(m, X, y, cv=cv, scoring="f1") for nome, m in modelos.items()})


def bootstrap_f1(y, pred, n=2000, semente=0):
    rng = np.random.default_rng(semente)
    idx = rng.integers(0, len(y), (n, len(y)))
    return np.array([f1_score(y[i], pred[i]) for i in idx])


def texto_como_autopilot(treino, teste):
    """Estado e telefone viram TF-IDF, como nos candidatos do Autopilot."""
    tf = TfidfVectorizer(token_pattern=r"[^\s-]+")
    a = tf.fit_transform(treino.State + " " + treino.Phone)
    b = tf.transform(teste.State + " " + teste.Phone)
    Xa = sparse.hstack([sparse.csr_matrix(atributos(treino).to_numpy()), a]).tocsr()
    Xb = sparse.hstack([sparse.csr_matrix(atributos(teste).to_numpy()), b]).tocsr()
    return Xa, Xb, len(tf.vocabulary_)


def importancia(modelo, X, y, n=10, semente=0):
    r = permutation_importance(modelo, X, y, scoring="f1", n_repeats=n, random_state=semente, n_jobs=1)
    return pd.DataFrame({"queda no f1": r.importances_mean, "desvio": r.importances_std},
                        index=X.columns).sort_values("queda no f1", ascending=False)


def auc_sozinha(X, y):
    """AUC de cada coluna sozinha, virada para cima quando a relação é inversa."""
    return pd.Series({c: max(roc_auc_score(y, X[c]), 1 - roc_auc_score(y, X[c])) for c in X}).sort_values(
        ascending=False)
