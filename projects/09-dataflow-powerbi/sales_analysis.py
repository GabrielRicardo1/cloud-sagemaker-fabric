"""Notebook calculations: how the spreadsheet seems to have been generated and how much of the ranking is chance."""
import numpy as np
import pandas as pd
from scipy import stats

PRICE_MIN, PRICE_MAX = 10.0, 1000.0
QTY_MAX = 20


def generation_tests(t):
    """p-values for the hypotheses that each column was drawn independently of the others."""
    unit_price = t["Preco Unitario"]
    qty_counts = t["Quantidade"].value_counts().reindex(range(1, QTY_MAX + 1), fill_value=0)
    return {
        "uniform price between 10 and 1,000 (KS)": stats.kstest(unit_price, "uniform", args=(PRICE_MIN, PRICE_MAX - PRICE_MIN)).pvalue,
        "same price across products (Kruskal-Wallis)": stats.kruskal(*[g for _, g in unit_price.groupby(t["Produto"])]).pvalue,
        "same price across categories (Kruskal-Wallis)": stats.kruskal(*[g for _, g in unit_price.groupby(t["Categoria"])]).pvalue,
        "uniform quantity from 1 to 20 (chi-square)": stats.chisquare(qty_counts).pvalue,
        "equal chance for each category (chi-square)": stats.chisquare(t["Categoria"].value_counts()).pvalue,
        "store independent of region (chi-square)": stats.chi2_contingency(pd.crosstab(t["Loja"], t["Regiao"])).pvalue,
    }


def simulate_shares(n_rows=100, n_groups=5, n_sim=20000, seed=0):
    """Share of value of each group in spreadsheets drawn the way this one seems to have been.

    Group, quantity (1 to 20) and unit price (10 to 1,000, 2 decimal places) are drawn
    independently: every group has the same chance, so any difference between them
    is chance. Returns an n_sim x n_groups matrix.
    """
    rng = np.random.default_rng(seed)
    group = rng.integers(0, n_groups, (n_sim, n_rows))
    value = rng.integers(1, QTY_MAX + 1, (n_sim, n_rows)) * np.round(rng.uniform(PRICE_MIN, PRICE_MAX, (n_sim, n_rows)), 2)
    total = np.stack([(value * (group == k)).sum(axis=1) for k in range(n_groups)], axis=1)
    return total / total.sum(axis=1, keepdims=True)


def chance_of_leading(t, column, measure="Valor Total", n_boot=20000, seed=0):
    """Over resamples of the 100 rows, the fraction of times each group comes first."""
    rng = np.random.default_rng(seed)
    names = sorted(t[column].unique())
    code = t[column].map({n: i for i, n in enumerate(names)}).to_numpy()
    weight = t[measure].to_numpy(dtype=float)
    idx = rng.integers(0, len(t), (n_boot, len(t)))
    total = np.stack([(weight[idx] * (code[idx] == k)).sum(axis=1) for k in range(len(names))], axis=1)
    leader = np.bincount(total.argmax(axis=1), minlength=len(names)) / n_boot
    return pd.Series(leader, index=names).sort_values(ascending=False)


def compare_with_random(t, column, simulation):
    """Observed share of each group, the 90% range of one group under random draws, and the
    chance that a draw gives a leader as large and a last place as small as the observed ones."""
    obs = t.groupby(column)["Valor Total"].sum()
    obs = (obs / obs.sum()).sort_values(ascending=False)
    band = np.percentile(simulation[:, 0], [5, 95])
    return {
        "shares": obs,
        "range_90": tuple(band),
        "p_leader": float((simulation.max(axis=1) >= obs.max()).mean()),
        "p_last": float((simulation.min(axis=1) <= obs.min()).mean()),
        "max_min_ratio": float(obs.max() / obs.min()),
        "p_ratio": float((simulation.max(axis=1) / simulation.min(axis=1) >= obs.max() / obs.min()).mean()),
    }
