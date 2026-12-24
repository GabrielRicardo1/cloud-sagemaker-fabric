"""A pergunta da diretoria com dado de verdade: prever o retorno de uma carteira a partir dos retornos dos ativos.

Retornos diários de ações da B3 (preços ajustados de 2014 a 2026, do Lastro, montado a
partir do COTAHIST) e duas carteiras:

- uma de pesos conhecidos, rebalanceada todo dia, em que o retorno é exatamente a soma
  dos retornos ponderados;
- o Ibovespa, cuja carteira teórica muda a cada quadrimestre e inclui ações que não
  estão na base.

Os retornos estão em pontos percentuais (1,0 = 1% no dia).
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

AQUI = Path(__file__).parent
PRECOS = AQUI / "dados" / "precos_diarios.csv.gz"
CORTE = "2020-01-01"  # treino até 2019, teste de 2020 em diante


def carregar_retornos(caminho=PRECOS):
    """Retornos diários do Ibovespa e das ações com preço em todos os dias da base."""
    p = pd.read_csv(caminho, index_col="data", parse_dates=["data"])
    acoes = [c for c in p.columns if c not in ("IBOV", "USD") and p[c].notna().all()]
    r = p[["IBOV"] + acoes].pct_change(fill_method=None).iloc[1:] * 100
    return r[acoes], r["IBOV"]


def carteira_conhecida(X, semente=0):
    """Pesos sorteados (somam 1) e o retorno diário da carteira rebalanceada todo dia."""
    w = np.random.default_rng(semente).dirichlet(np.ones(X.shape[1]))
    return pd.Series(w, index=X.columns), X @ w


def lgbm(semente=0):
    return lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31,
                             random_state=semente, verbose=-1)


def prever_fixo(modelo, X, y, corte=CORTE):
    tr = X.index < corte
    modelo.fit(X[tr], y[tr])
    return pd.Series(modelo.predict(X[~tr]), index=X.index[~tr])


def prever_janela(X, y, corte=CORTE, janela=250, passo=63):
    """Regressão linear reestimada a cada `passo` dias com os `janela` dias anteriores."""
    teste = np.flatnonzero(X.index >= corte)
    prev = np.empty(len(teste))
    for k in range(0, len(teste), passo):
        bloco = teste[k:k + passo]
        ini = bloco[0]
        m = LinearRegression().fit(X.iloc[ini - janela:ini], y.iloc[ini - janela:ini])
        prev[k:k + passo] = m.predict(X.iloc[bloco])
    return pd.Series(prev, index=X.index[teste])


def metricas(prev, real):
    real = real.loc[prev.index]
    e = prev - real
    return {
        "rmse": float(np.sqrt((e ** 2).mean())),
        "r2": float(1 - (e ** 2).sum() / ((real - real.mean()) ** 2).sum()),
        "pior_erro": float(e.abs().max()),
        "dia_pior": e.abs().idxmax().date().isoformat(),
    }


def fora_da_faixa(y, corte=CORTE):
    """Dias do teste com retorno maior ou menor que qualquer dia do treino."""
    tr = y.index < corte
    lo, hi = y[tr].min(), y[tr].max()
    te = y[~tr]
    return te[(te < lo) | (te > hi)], (lo, hi)
