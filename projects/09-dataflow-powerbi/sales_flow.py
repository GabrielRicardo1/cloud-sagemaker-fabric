"""Versão em pandas da consulta do Dataflow (fabric/vendas.pq) e das medidas DAX (fabric/medidas.dax).

A ordem dos passos é a mesma da consulta M: lê a aba Dados, promove o cabeçalho,
apara os textos, converte os números, descarta o que não converte ou não faz
sentido e calcula o preço por unidade com 4 casas, como o tipo Moeda do Power Query.
"""
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
PLANILHA = AQUI / "dados" / "Dados_Vendas.xlsx"

TEXTOS = ["Categoria", "Produto", "Loja", "Regiao"]
NUMEROS = ["Quantidade", "Valor Total"]
COLUNAS = TEXTOS + NUMEROS
DIMENSOES = ["Categoria", "Loja", "Regiao", "Produto"]


def ler_planilha(caminho=PLANILHA, aba="Dados"):
    """Aba crua, com o cabeçalho ainda na primeira linha (o que o Excel.Workbook devolve)."""
    return pd.read_excel(caminho, sheet_name=aba, header=None, dtype=object)


def promover_cabecalho(bruto):
    tabela = bruto.iloc[1:].reset_index(drop=True)
    tabela.columns = [str(c).strip() for c in bruto.iloc[0]]
    faltam = [c for c in COLUNAS if c not in tabela.columns]
    if faltam:
        raise ValueError(f"colunas ausentes na planilha: {faltam}")
    return tabela[COLUNAS]


def _texto(s):
    s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
    return s.where(s.map(lambda v: isinstance(v, str) and v != ""))


def transformar(bruto):
    """Devolve (tabela tratada, linhas descartadas com o motivo)."""
    t = promover_cabecalho(bruto).copy()
    t["linha_planilha"] = np.arange(len(t)) + 2  # linha 1 é o cabeçalho
    for c in TEXTOS:
        t[c] = _texto(t[c])
    for c in NUMEROS:
        t[c] = pd.to_numeric(t[c], errors="coerce")

    motivo = pd.Series("", index=t.index)
    regras = [
        (t[TEXTOS].isna().any(axis=1), "texto vazio"),
        (t[NUMEROS].isna().any(axis=1), "número vazio ou inválido"),
        (t["Quantidade"] <= 0, "quantidade não positiva"),
        (t["Quantidade"] % 1 != 0, "quantidade fracionada"),
        (t["Valor Total"] <= 0, "valor não positivo"),
    ]
    for falha, texto in regras:  # fica o primeiro motivo encontrado
        motivo = motivo.mask((motivo == "") & falha.fillna(False), texto)

    descartadas = t[motivo != ""].assign(motivo=motivo[motivo != ""])
    t = t[motivo == ""].copy()
    t["Quantidade"] = t["Quantidade"].astype("int64")
    t["Valor Total"] = t["Valor Total"].round(4)
    t["Preco Unitario"] = (t["Valor Total"] / t["Quantidade"]).round(4)
    return t.reset_index(drop=True), descartadas.reset_index(drop=True)


def carregar(caminho=PLANILHA):
    return transformar(ler_planilha(caminho))[0]


def produtos_em_mais_de_uma_categoria(tabela):
    n = tabela.groupby("Produto")["Categoria"].nunique()
    return sorted(n[n > 1].index)


def filtrar(tabela, filtros=None):
    """filtros: {coluna: [valores]}; lista vazia ou ausente não filtra."""
    mascara = pd.Series(True, index=tabela.index)
    for coluna, valores in (filtros or {}).items():
        if valores:
            mascara &= tabela[coluna].isin(valores)
    return tabela[mascara]


def medidas(tabela):
    """As medidas de fabric/medidas.dax no contexto da tabela recebida."""
    quantidade = int(tabela["Quantidade"].sum())
    valor = float(tabela["Valor Total"].sum())
    vendas = len(tabela)
    return {
        "quantidade": quantidade,
        "valor": valor,
        "vendas": vendas,
        "preco_medio_unidade": valor / quantidade if quantidade else None,
        "valor_medio_venda": valor / vendas if vendas else None,
    }


def agrupar(tabela, por, filtros=None):
    """Uma linha por valor de `por`, com as medidas, o % do valor e o ranking.

    O % e o ranking usam o total dos filtros recebidos (ALLSELECTED no DAX):
    o filtro do próprio eixo não entra, como num visual do Power BI.
    """
    base = filtrar(tabela, {k: v for k, v in (filtros or {}).items() if k != por})
    g = base.groupby(por).agg(
        quantidade=("Quantidade", "sum"), valor=("Valor Total", "sum"), vendas=("Valor Total", "size")
    )
    total = g["valor"].sum()
    g["preco_medio_unidade"] = g["valor"] / g["quantidade"]
    g["pct_valor"] = g["valor"] / total if total else np.nan
    g["ranking"] = g["valor"].rank(method="dense", ascending=False).astype(int)
    return g.sort_values(["valor"], ascending=False)


def dados_painel(tabela):
    """O que o painel HTML recebe: listas de categorias e as vendas em arrays curtos."""
    listas = {c: sorted(tabela[c].unique()) for c in DIMENSOES}
    linhas = [
        [listas[c].index(r[c]) for c in DIMENSOES] + [int(r["Quantidade"]), float(r["Valor Total"])]
        for _, r in tabela.iterrows()
    ]
    return {"dimensoes": DIMENSOES, "listas": listas, "linhas": linhas}
