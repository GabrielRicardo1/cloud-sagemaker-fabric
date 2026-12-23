"""Orçamento mensal dos três cenários a partir de cenarios.json e dos preços da AWS.

Cada linha de custo é preço x quantidade, e a quantidade é o produto de
premissas do cenário (vezes um fator de unidade). A calculadora em HTML faz a
mesma conta em JavaScript (calculadora/custo.js) sobre os mesmos arquivos.
"""
import json
import math
from pathlib import Path

import pandas as pd

import precos as _precos

AQUI = Path(__file__).parent
CONFIG = json.loads((AQUI / "cenarios.json").read_text(encoding="utf-8"))
CENARIOS = CONFIG["cenarios"]
CAMADAS = CONFIG["camadas"]
COMPROMISSOS = {"sob_demanda": "Sob demanda", "1yr": "Savings Plan 1 ano", "3yr": "Savings Plan 3 anos"}


def carregar_precos():
    return _precos.carregar()


def custo_faixas(faixas, qtd):
    """Custo de uma quantidade em preço por faixa: cada faixa cobra só o que cai dentro dela."""
    total = 0.0
    for ini, fim, preco in faixas:
        if qtd <= ini:
            break
        topo = qtd if fim is None else min(qtd, fim)
        total += (topo - ini) * preco
    return total


def valores(cenario, ajustes=None):
    """Premissas do cenário com os ajustes aplicados e os derivados calculados."""
    c = CENARIOS[cenario]
    v = {k: p["valor"] for k, p in c["parametros"].items()}
    v.update({k: o["valor"] for k, o in c.get("opcoes", {}).items()})
    for k, val in (ajustes or {}).items():
        if k not in v:
            raise KeyError(f"{cenario} não tem a premissa {k}")
        v[k] = val
    for k, d in c.get("derivados", {}).items():
        v[k] = d.get("fator", 1) * math.prod(v[q] for q in d["qtd"])
    return v


def orcar(cenario, regiao="us-east-1", compromisso="sob_demanda", ajustes=None, tabela=None):
    """Uma linha por item, com quantidade, preço unitário efetivo e custo mensal em US$.
    Item sem preço na região fica com custo NaN e disponivel=False."""
    tabela = tabela or carregar_precos()
    v = valores(cenario, ajustes)
    linhas = []
    for ln in CENARIOS[cenario]["linhas"]:
        if any(v[k] != val for k, val in ln.get("quando", {}).items()):
            continue
        qtd = ln.get("fator", 1) * math.prod(v[q] for q in ln["qtd"])
        item = tabela["itens"][ln["preco"]]
        p = item.get(regiao)
        if p is None:
            custo, disponivel = float("nan"), False
        else:
            plano = p.get("savings_plan", {}).get(compromisso)
            faixas = [[0, None, plano]] if plano is not None else p["faixas"]
            custo, disponivel = custo_faixas(faixas, qtd), True
        linhas.append({
            "servico": ln["servico"], "item": ln["item"], "camada": ln["camada"],
            "quantidade": qtd, "unidade": item.get("unidade"),
            "custo_usd": custo, "disponivel": disponivel,
        })
    df = pd.DataFrame(linhas)
    df["preco_unitario"] = df.custo_usd / df.quantidade.where(df.quantidade > 0)
    return df


def total(cenario, **kw):
    """Soma do mês; NaN se algum item não existe na região (não esconde o buraco)."""
    df = orcar(cenario, **kw)
    return df.custo_usd.sum() if df.disponivel.all() else float("nan")


def por_camada(df):
    return df.groupby("camada").custo_usd.sum().reindex(CAMADAS).dropna()


def custo_unitario(cenario, **kw):
    """Custo mensal dividido pela unidade de negócio do cenário (pedido, previsão, conversa)."""
    u = CENARIOS[cenario]["unidade_negocio"]
    v = valores(cenario, kw.get("ajustes"))
    return total(cenario, **kw) / (v[u["param"]] * u.get("fator", 1))


def sensibilidade(cenario, fator=2.0, **kw):
    """Total com cada premissa dividida e multiplicada por `fator`, uma de cada vez.
    Premissas que só aparecem multiplicadas juntas (RPU x horas x dias) dão o mesmo
    resultado e viram uma linha só."""
    base = total(cenario, **kw)
    ajustes = kw.pop("ajustes", None) or {}
    v = valores(cenario, ajustes)
    grupos = {}
    for nome, p in CENARIOS[cenario]["parametros"].items():
        res = tuple(round(total(cenario, ajustes={**ajustes, nome: v[nome] * m}, **kw), 6)
                    for m in (1 / fator, fator))
        grupos.setdefault(res, []).append((nome, p["rotulo"]))
    linhas = [{"premissa": " x ".join(r for _, r in itens),
               "params": [n for n, _ in itens],
               "menor": menor, "maior": maior, "amplitude": maior - menor}
              for (menor, maior), itens in grupos.items()]
    df = pd.DataFrame(linhas).sort_values("amplitude", ascending=False, ignore_index=True)
    df.attrs["base"] = base
    return df


def custo_llm(conversas_mes, regiao="us-east-1", compromisso="sob_demanda", tabela=None, ajustes=None):
    """Custo mensal só da geração de texto no cenário grande: endpoint próprio x Bedrock.
    O endpoint é fixo (instâncias x 730 h); o Bedrock cresce com os tokens."""
    tabela = tabela or carregar_precos()
    ajustes = dict(ajustes or {})
    v = valores("grande", ajustes)
    usuarios_mil = conversas_mes / (1000 * v["conversas_usuario"])
    out = {}
    for hosp in ("endpoint", "bedrock"):
        df = orcar("grande", regiao=regiao, compromisso=compromisso, tabela=tabela,
                   ajustes={**ajustes, "hospedagem": hosp, "usuarios_mil": usuarios_mil})
        sel = df.item.str.startswith("Endpoint") if hosp == "endpoint" else df.servico.eq("Amazon Bedrock")
        out[hosp] = df.loc[sel, "custo_usd"].sum(min_count=1)
    return out


def equilibrio_llm(regiao="us-east-1", compromisso="sob_demanda", tabela=None, ajustes=None):
    """Conversas por mês em que o endpoint próprio passa a custar o mesmo que o Bedrock."""
    a = custo_llm(1_000_000, regiao, compromisso, tabela, ajustes)
    custo_por_conversa = a["bedrock"] / 1_000_000
    return a["endpoint"] / custo_por_conversa


def vazao_equilibrio(regiao="us-east-1", compromisso="sob_demanda", tabela=None, ajustes=None):
    """Tokens por segundo que cada instância do endpoint precisa servir, 24 horas por
    dia, para custar o mesmo que o Bedrock. Como o endpoint escala por instância, o
    equilíbrio não depende do volume: ou a instância passa dessa vazão, ou nunca compensa."""
    v = valores("grande", ajustes)
    conversas = equilibrio_llm(regiao, compromisso, tabela, ajustes)
    tokens = conversas * (v["tokens_entrada"] + v["tokens_saida"])
    return tokens / (v["instancias_endpoint"] * 730 * 3600)
