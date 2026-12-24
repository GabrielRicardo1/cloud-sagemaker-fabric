"""Monthly budget of the three scenarios, from scenarios.json and the AWS prices.

Each cost line is price x quantity, and the quantity is the product of the
scenario's assumptions (times a unit factor). The HTML calculator does the same
math in JavaScript (calculator/cost.js) on the same files.

The JSON files keep their Portuguese schema (cenarios, parametros, valor,
linhas...), and the DataFrames keep the matching Portuguese column names
(servico, item, camada, custo_usd...), because the notebook prints them.
"""
import json
import math
from pathlib import Path

import pandas as pd

import prices as _prices

HERE = Path(__file__).parent
CONFIG = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
SCENARIOS = CONFIG["cenarios"]
LAYERS = CONFIG["camadas"]
# labels shown in the notebook tables, kept in Portuguese
COMMITMENTS = {"sob_demanda": "Sob demanda", "1yr": "Savings Plan 1 ano", "3yr": "Savings Plan 3 anos"}


def load_prices():
    return _prices.load()


def tiered_cost(tiers, qty):
    """Cost of a quantity under tiered pricing: each tier charges only what falls inside it."""
    total = 0.0
    for start, end, price in tiers:
        if qty <= start:
            break
        top = qty if end is None else min(qty, end)
        total += (top - start) * price
    return total


def assumptions(scenario, overrides=None):
    """Scenario assumptions with the overrides applied and the derived values computed."""
    c = SCENARIOS[scenario]
    v = {k: p["valor"] for k, p in c["parametros"].items()}
    v.update({k: o["valor"] for k, o in c.get("opcoes", {}).items()})
    for k, val in (overrides or {}).items():
        if k not in v:
            raise KeyError(f"{scenario} has no assumption {k}")
        v[k] = val
    for k, d in c.get("derivados", {}).items():
        v[k] = d.get("fator", 1) * math.prod(v[q] for q in d["qtd"])
    return v


def estimate(scenario, region="us-east-1", commitment="sob_demanda", overrides=None, table=None):
    """One row per item, with quantity, effective unit price and monthly cost in USD.
    An item with no price in the region gets a NaN cost and disponivel=False."""
    table = table or load_prices()
    v = assumptions(scenario, overrides)
    rows = []
    for ln in SCENARIOS[scenario]["linhas"]:
        if any(v[k] != val for k, val in ln.get("quando", {}).items()):
            continue
        qty = ln.get("fator", 1) * math.prod(v[q] for q in ln["qtd"])
        item = table["itens"][ln["preco"]]
        p = item.get(region)
        if p is None:
            cost, available = float("nan"), False
        else:
            plan = p.get("savings_plan", {}).get(commitment)
            tiers = [[0, None, plan]] if plan is not None else p["faixas"]
            cost, available = tiered_cost(tiers, qty), True
        rows.append({
            "servico": ln["servico"], "item": ln["item"], "camada": ln["camada"],
            "quantidade": qty, "unidade": item.get("unidade"),
            "custo_usd": cost, "disponivel": available,
        })
    df = pd.DataFrame(rows)
    df["preco_unitario"] = df.custo_usd / df.quantidade.where(df.quantidade > 0)
    return df


def total(scenario, **kw):
    """Monthly sum; NaN if any item does not exist in the region (the gap is not hidden)."""
    df = estimate(scenario, **kw)
    return df.custo_usd.sum() if df.disponivel.all() else float("nan")


def by_layer(df):
    return df.groupby("camada").custo_usd.sum().reindex(LAYERS).dropna()


def unit_cost(scenario, **kw):
    """Monthly cost divided by the scenario's business unit (order, prediction, conversation)."""
    u = SCENARIOS[scenario]["unidade_negocio"]
    v = assumptions(scenario, kw.get("overrides"))
    return total(scenario, **kw) / (v[u["param"]] * u.get("fator", 1))


def sensitivity(scenario, factor=2.0, **kw):
    """Total with each assumption divided and multiplied by `factor`, one at a time.
    Assumptions that only appear multiplied together (RPU x hours x days) give the same
    result and collapse into a single row."""
    base = total(scenario, **kw)
    overrides = kw.pop("overrides", None) or {}
    v = assumptions(scenario, overrides)
    groups = {}
    for name, p in SCENARIOS[scenario]["parametros"].items():
        res = tuple(round(total(scenario, overrides={**overrides, name: v[name] * m}, **kw), 6)
                    for m in (1 / factor, factor))
        groups.setdefault(res, []).append((name, p["rotulo"]))
    rows = [{"premissa": " x ".join(label for _, label in items),
             "params": [n for n, _ in items],
             "menor": low, "maior": high, "amplitude": high - low}
            for (low, high), items in groups.items()]
    df = pd.DataFrame(rows).sort_values("amplitude", ascending=False, ignore_index=True)
    df.attrs["base"] = base
    return df


def llm_cost(conversations_month, region="us-east-1", commitment="sob_demanda", table=None, overrides=None):
    """Monthly cost of text generation alone in the large scenario: own endpoint vs Bedrock.
    The endpoint is fixed (instances x 730 h); Bedrock grows with the tokens."""
    table = table or load_prices()
    overrides = dict(overrides or {})
    v = assumptions("grande", overrides)
    thousand_users = conversations_month / (1000 * v["conversas_usuario"])
    out = {}
    for hosting in ("endpoint", "bedrock"):
        df = estimate("grande", region=region, commitment=commitment, table=table,
                      overrides={**overrides, "hospedagem": hosting, "usuarios_mil": thousand_users})
        sel = df.item.str.startswith("Endpoint") if hosting == "endpoint" else df.servico.eq("Amazon Bedrock")
        out[hosting] = df.loc[sel, "custo_usd"].sum(min_count=1)
    return out


def llm_breakeven(region="us-east-1", commitment="sob_demanda", table=None, overrides=None):
    """Conversations per month at which the own endpoint costs the same as Bedrock."""
    a = llm_cost(1_000_000, region, commitment, table, overrides)
    cost_per_conversation = a["bedrock"] / 1_000_000
    return a["endpoint"] / cost_per_conversation


def breakeven_throughput(region="us-east-1", commitment="sob_demanda", table=None, overrides=None):
    """Tokens per second each endpoint instance has to serve, 24 hours a day, to cost
    the same as Bedrock. Since the endpoint scales by instance, the breakeven does not
    depend on volume: either the instance exceeds this throughput or it never pays off."""
    v = assumptions("grande", overrides)
    conversations = llm_breakeven(region, commitment, table, overrides)
    tokens = conversations * (v["tokens_entrada"] + v["tokens_saida"])
    return tokens / (v["instancias_endpoint"] * 730 * 3600)
