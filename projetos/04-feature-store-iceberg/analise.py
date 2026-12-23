"""Dados do curso, histórico de features por cliente e o teste do vazamento."""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from loja import preparar

PASTA = Path(__file__).parent / "dados"


def carregar(pasta=PASTA):
    return {n: preparar(pd.read_csv(Path(pasta) / f"{n}.csv.gz")) for n in ("clientes", "produtos", "pedidos")}


def faixas_idade(clientes):
    return [c for c in clientes if c.startswith("idade_")]


def categorias(produtos):
    return [c for c in produtos if c.startswith("category_")]


def checar(d):
    c, p, o = d["clientes"], d["produtos"], d["pedidos"]
    t = pd.to_datetime(o.event_time)
    return {
        "clientes": len(c),
        "produtos": len(p),
        "pedidos": len(o),
        "clientes sem faixa de idade": int((c[faixas_idade(c)].sum(axis=1) == 0).sum()),
        "produtos com mais de uma categoria": int((p[categorias(p)].sum(axis=1) != 1).sum()),
        "produtos que nunca foram pedidos": int((~p.id_produto.isin(o.id_produto)).sum()),
        "pedidos com cliente desconhecido": int((~o.id_cliente.isin(c.id_cliente)).sum()),
        "pedidos com produto desconhecido": int((~o.id_produto.isin(p.id_produto)).sum()),
        "segundos entre o primeiro e o último pedido": round((t.max() - t.min()).total_seconds(), 1),
    }


def historico_clientes(pedidos):
    """Uma versão do cliente a cada momento em que ele faz pedido: quantos pedidos tem
    e que fração deles foi novo_pedido, contando os pedidos daquele instante."""
    g = (
        pedidos.groupby(["id_cliente", "event_time"], as_index=False)
        .agg(n=("novo_pedido", "size"), s=("novo_pedido", "sum"))
        .sort_values(["id_cliente", "event_time"])
    )
    g["pedidos_ate_agora"] = g.groupby("id_cliente").n.cumsum().astype("int64")
    g["taxa_novo"] = g.groupby("id_cliente").s.cumsum() / g.pedidos_ate_agora
    return g[["id_cliente", "event_time", "pedidos_ate_agora", "taxa_novo"]].reset_index(drop=True)


def ordenar(base):
    return base.sort_values(["event_time", "id_pedido"]).reset_index(drop=True)


def auc(base, col="taxa_novo"):
    # sem histórico vira -1: fica no fim do ranking sem usar o rótulo de ninguém
    return roc_auc_score(base.novo_pedido, base[col].fillna(-1))


def matriz(base, clientes, produtos):
    d = ordenar(base.merge(clientes.drop(columns="event_time"), on="id_cliente").merge(
        produtos.drop(columns="event_time"), on="id_produto"))
    cols = (["quantidade", "num_dias_ativos_des_ultima_compra", "genero", "casado", "num_dias_ativo",
             "pedidos_ate_agora", "taxa_novo"] + faixas_idade(clientes) + categorias(produtos))
    return d[cols].astype(float), d.novo_pedido.to_numpy()


def modelo(semente=0):
    return xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, n_jobs=1, random_state=semente)


def validacao_x_producao(bases, clientes, produtos, fracao_treino=0.8):
    """Treina nos primeiros 80% dos pedidos e mede nos últimos 20%.
    bases: dict com a base montada de cada jeito (mesmos pedidos, mesma ordem)."""
    X = {k: matriz(b, clientes, produtos) for k, b in bases.items()}
    corte = int(len(next(iter(X.values()))[1]) * fracao_treino)
    res = {}
    for treino in bases:
        Xt, yt = X[treino]
        m = modelo().fit(Xt[:corte], yt[:corte])
        for teste in bases:
            Xv, yv = X[teste]
            res[(treino, teste)] = roc_auc_score(yv[corte:], m.predict_proba(Xv[corte:])[:, 1])
    return res


def auc_por_coluna(d):
    o = d["pedidos"].merge(d["clientes"].drop(columns="event_time"), on="id_cliente")
    cols = ["quantidade", "num_dias_ativos_des_ultima_compra", "genero", "casado", "num_dias_ativo"]
    return {c: roc_auc_score(o.novo_pedido, o[c]) for c in cols}


def faixa_auc_ao_acaso(y, n=200, semente=0):
    """AUC de notas aleatórias com o mesmo rótulo: quanto 0,50 oscila só por sorte."""
    rng = np.random.default_rng(semente)
    v = [roc_auc_score(y, rng.random(len(y))) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])
