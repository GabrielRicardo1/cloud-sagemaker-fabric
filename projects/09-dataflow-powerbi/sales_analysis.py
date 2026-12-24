"""Contas do notebook: como a planilha parece ter sido gerada e quanto do ranking é sorteio."""
import numpy as np
import pandas as pd
from scipy import stats

PRECO_MIN, PRECO_MAX = 10.0, 1000.0
QTD_MAX = 20


def testes_de_geracao(t):
    """p-valores das hipóteses de que cada coluna foi sorteada sem relação com as outras."""
    pu = t["Preco Unitario"]
    contagem_qtd = t["Quantidade"].value_counts().reindex(range(1, QTD_MAX + 1), fill_value=0)
    return {
        "preço uniforme entre 10 e 1.000 (KS)": stats.kstest(pu, "uniform", args=(PRECO_MIN, PRECO_MAX - PRECO_MIN)).pvalue,
        "preço igual entre produtos (Kruskal-Wallis)": stats.kruskal(*[g for _, g in pu.groupby(t["Produto"])]).pvalue,
        "preço igual entre categorias (Kruskal-Wallis)": stats.kruskal(*[g for _, g in pu.groupby(t["Categoria"])]).pvalue,
        "quantidade uniforme de 1 a 20 (qui-quadrado)": stats.chisquare(contagem_qtd).pvalue,
        "categoria com a mesma chance (qui-quadrado)": stats.chisquare(t["Categoria"].value_counts()).pvalue,
        "loja independente da região (qui-quadrado)": stats.chi2_contingency(pd.crosstab(t["Loja"], t["Regiao"])).pvalue,
    }


def simular_participacoes(n_linhas=100, n_grupos=5, n_sim=20000, semente=0):
    """Fatia do valor de cada grupo em planilhas sorteadas do jeito que esta parece ter sido.

    Grupo, quantidade (1 a 20) e preço por unidade (10 a 1.000, 2 casas) sorteados
    de forma independente: todo grupo tem a mesma chance, então qualquer diferença
    entre eles é sorteio. Devolve uma matriz n_sim x n_grupos.
    """
    rng = np.random.default_rng(semente)
    grupo = rng.integers(0, n_grupos, (n_sim, n_linhas))
    valor = rng.integers(1, QTD_MAX + 1, (n_sim, n_linhas)) * np.round(rng.uniform(PRECO_MIN, PRECO_MAX, (n_sim, n_linhas)), 2)
    soma = np.stack([(valor * (grupo == k)).sum(axis=1) for k in range(n_grupos)], axis=1)
    return soma / soma.sum(axis=1, keepdims=True)


def chance_de_liderar(t, coluna, medida="Valor Total", n_boot=20000, semente=0):
    """Em reamostras das 100 linhas, a fração das vezes em que cada grupo fica em primeiro."""
    rng = np.random.default_rng(semente)
    nomes = sorted(t[coluna].unique())
    codigo = t[coluna].map({n: i for i, n in enumerate(nomes)}).to_numpy()
    peso = t[medida].to_numpy(dtype=float)
    idx = rng.integers(0, len(t), (n_boot, len(t)))
    soma = np.stack([(peso[idx] * (codigo[idx] == k)).sum(axis=1) for k in range(len(nomes))], axis=1)
    lider = np.bincount(soma.argmax(axis=1), minlength=len(nomes)) / n_boot
    return pd.Series(lider, index=nomes).sort_values(ascending=False)


def comparar_com_sorteio(t, coluna, simulacao):
    """Fatia observada de cada grupo, faixa de 90% de um grupo no sorteio e a chance de um
    sorteio dar um líder tão grande e um último tão pequeno quanto os observados."""
    obs = t.groupby(coluna)["Valor Total"].sum()
    obs = (obs / obs.sum()).sort_values(ascending=False)
    faixa = np.percentile(simulacao[:, 0], [5, 95])
    return {
        "fatias": obs,
        "faixa_90": tuple(faixa),
        "p_lider": float((simulacao.max(axis=1) >= obs.max()).mean()),
        "p_ultimo": float((simulacao.min(axis=1) <= obs.min()).mean()),
        "razao_maior_menor": float(obs.max() / obs.min()),
        "p_razao": float((simulacao.max(axis=1) / simulacao.min(axis=1) >= obs.max() / obs.min()).mean()),
    }
