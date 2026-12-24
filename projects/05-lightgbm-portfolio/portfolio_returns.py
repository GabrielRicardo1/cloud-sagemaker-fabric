"""The board's question with real data: predict a portfolio's return from the returns of its assets.

Daily returns of B3 stocks (adjusted prices from 2014 to 2026, from Lastro, built from
COTAHIST) and two portfolios:

- one with known weights, rebalanced every day, whose return is exactly the sum of the
  weighted returns;
- the Ibovespa, whose theoretical portfolio changes every four months and includes stocks
  that are not in the base.

Returns are in percentage points (1.0 = 1% in the day).
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).parent
PRICES = HERE / "data" / "daily_prices.csv.gz"
CUTOFF = "2020-01-01"  # train through 2019, test from 2020 on


def load_returns(path=PRICES):
    """Daily returns of the Ibovespa and of the stocks with a price on every day of the base."""
    p = pd.read_csv(path, index_col="data", parse_dates=["data"])
    stocks = [c for c in p.columns if c not in ("IBOV", "USD") and p[c].notna().all()]
    r = p[["IBOV"] + stocks].pct_change(fill_method=None).iloc[1:] * 100
    return r[stocks], r["IBOV"]


def known_portfolio(X, seed=0):
    """Random weights (summing to 1) and the daily return of the portfolio rebalanced every day."""
    w = np.random.default_rng(seed).dirichlet(np.ones(X.shape[1]))
    return pd.Series(w, index=X.columns), X @ w


def lgbm(seed=0):
    return lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31,
                             random_state=seed, verbose=-1)


def predict_fixed(model, X, y, cutoff=CUTOFF):
    tr = X.index < cutoff
    model.fit(X[tr], y[tr])
    return pd.Series(model.predict(X[~tr]), index=X.index[~tr])


def predict_rolling(X, y, cutoff=CUTOFF, window=250, step=63):
    """Linear regression refit every `step` days on the previous `window` days."""
    test = np.flatnonzero(X.index >= cutoff)
    pred = np.empty(len(test))
    for k in range(0, len(test), step):
        block = test[k:k + step]
        start = block[0]
        m = LinearRegression().fit(X.iloc[start - window:start], y.iloc[start - window:start])
        pred[k:k + step] = m.predict(X.iloc[block])
    return pd.Series(pred, index=X.index[test])


def metrics(pred, actual):
    actual = actual.loc[pred.index]
    e = pred - actual
    return {
        "rmse": float(np.sqrt((e ** 2).mean())),
        "r2": float(1 - (e ** 2).sum() / ((actual - actual.mean()) ** 2).sum()),
        "worst_error": float(e.abs().max()),
        "worst_day": e.abs().idxmax().date().isoformat(),
    }


def out_of_range(y, cutoff=CUTOFF):
    """Test days with a return above or below every day of the training period."""
    tr = y.index < cutoff
    lo, hi = y[tr].min(), y[tr].max()
    te = y[~tr]
    return te[(te < lo) | (te > hi)], (lo, hi)
