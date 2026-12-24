"""Course data, per-customer feature history and the leakage test."""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from store import prepare

FOLDER = Path(__file__).parent / "data"
# the keys follow the Portuguese column names of the course data (id_cliente, id_produto, id_pedido)
FILES = {"clientes": "customers", "produtos": "products", "pedidos": "orders"}


def load(folder=FOLDER):
    return {k: prepare(pd.read_csv(Path(folder) / f"{f}.csv.gz")) for k, f in FILES.items()}


def age_bands(customers):
    return [c for c in customers if c.startswith("idade_")]


def categories(products):
    return [c for c in products if c.startswith("category_")]


def check(d):
    c, p, o = d["clientes"], d["produtos"], d["pedidos"]
    t = pd.to_datetime(o.event_time)
    return {
        "customers": len(c),
        "products": len(p),
        "orders": len(o),
        "customers without an age band": int((c[age_bands(c)].sum(axis=1) == 0).sum()),
        "products with more than one category": int((p[categories(p)].sum(axis=1) != 1).sum()),
        "products never ordered": int((~p.id_produto.isin(o.id_produto)).sum()),
        "orders with an unknown customer": int((~o.id_cliente.isin(c.id_cliente)).sum()),
        "orders with an unknown product": int((~o.id_produto.isin(p.id_produto)).sum()),
        "seconds between the first and the last order": round((t.max() - t.min()).total_seconds(), 1),
    }


def customer_history(orders):
    """One version of the customer at each moment they place an order: how many orders they have
    and what fraction of them was novo_pedido, counting the orders of that instant."""
    g = (
        orders.groupby(["id_cliente", "event_time"], as_index=False)
        .agg(n=("novo_pedido", "size"), s=("novo_pedido", "sum"))
        .sort_values(["id_cliente", "event_time"])
    )
    g["pedidos_ate_agora"] = g.groupby("id_cliente").n.cumsum().astype("int64")
    g["taxa_novo"] = g.groupby("id_cliente").s.cumsum() / g.pedidos_ate_agora
    return g[["id_cliente", "event_time", "pedidos_ate_agora", "taxa_novo"]].reset_index(drop=True)


def sort_orders(base):
    return base.sort_values(["event_time", "id_pedido"]).reset_index(drop=True)


def auc(base, col="taxa_novo"):
    # no history becomes -1: it goes to the bottom of the ranking without using anyone's label
    return roc_auc_score(base.novo_pedido, base[col].fillna(-1))


def design_matrix(base, customers, products):
    d = sort_orders(base.merge(customers.drop(columns="event_time"), on="id_cliente").merge(
        products.drop(columns="event_time"), on="id_produto"))
    cols = (["quantidade", "num_dias_ativos_des_ultima_compra", "genero", "casado", "num_dias_ativo",
             "pedidos_ate_agora", "taxa_novo"] + age_bands(customers) + categories(products))
    return d[cols].astype(float), d.novo_pedido.to_numpy()


def model(seed=0):
    return xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, n_jobs=1, random_state=seed)


def validation_vs_production(bases, customers, products, train_fraction=0.8):
    """Trains on the first 80% of the orders and evaluates on the last 20%.
    bases: dict with the base built in each way (same orders, same order)."""
    X = {k: design_matrix(b, customers, products) for k, b in bases.items()}
    cut = int(len(next(iter(X.values()))[1]) * train_fraction)
    res = {}
    for train in bases:
        Xt, yt = X[train]
        m = model().fit(Xt[:cut], yt[:cut])
        for test in bases:
            Xv, yv = X[test]
            res[(train, test)] = roc_auc_score(yv[cut:], m.predict_proba(Xv[cut:])[:, 1])
    return res


def auc_by_column(d):
    o = d["pedidos"].merge(d["clientes"].drop(columns="event_time"), on="id_cliente")
    cols = ["quantidade", "num_dias_ativos_des_ultima_compra", "genero", "casado", "num_dias_ativo"]
    return {c: roc_auc_score(o.novo_pedido, o[c]) for c in cols}


def random_auc_band(y, n=200, seed=0):
    """AUC of random scores against the same label: how much 0.50 moves by chance alone."""
    rng = np.random.default_rng(seed)
    v = [roc_auc_score(y, rng.random(len(y))) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])
