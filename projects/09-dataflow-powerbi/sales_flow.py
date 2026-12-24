"""pandas version of the Dataflow query (fabric/sales.pq) and of the DAX measures (fabric/measures.dax).

The steps follow the same order as the M query: read the Dados sheet, promote the header,
trim the texts, convert the numbers, drop what does not convert or does not make
sense, and compute the unit price with 4 decimal places, like the Power Query Currency type.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SPREADSHEET = HERE / "data" / "Dados_Vendas.xlsx"

TEXT_COLUMNS = ["Categoria", "Produto", "Loja", "Regiao"]
NUMERIC_COLUMNS = ["Quantidade", "Valor Total"]
COLUMNS = TEXT_COLUMNS + NUMERIC_COLUMNS
DIMENSIONS = ["Categoria", "Loja", "Regiao", "Produto"]


def read_spreadsheet(path=SPREADSHEET, sheet="Dados"):
    """Raw sheet, with the header still in the first row (what Excel.Workbook returns)."""
    return pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)


def promote_header(raw):
    table = raw.iloc[1:].reset_index(drop=True)
    table.columns = [str(c).strip() for c in raw.iloc[0]]
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"columns missing from the spreadsheet: {missing}")
    return table[COLUMNS]


def _text(s):
    s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
    return s.where(s.map(lambda v: isinstance(v, str) and v != ""))


def transform(raw):
    """Returns (clean table, dropped rows with the reason)."""
    t = promote_header(raw).copy()
    t["sheet_row"] = np.arange(len(t)) + 2  # row 1 is the header
    for c in TEXT_COLUMNS:
        t[c] = _text(t[c])
    for c in NUMERIC_COLUMNS:
        t[c] = pd.to_numeric(t[c], errors="coerce")

    reason = pd.Series("", index=t.index)
    rules = [
        (t[TEXT_COLUMNS].isna().any(axis=1), "empty text"),
        (t[NUMERIC_COLUMNS].isna().any(axis=1), "empty or invalid number"),
        (t["Quantidade"] <= 0, "non-positive quantity"),
        (t["Quantidade"] % 1 != 0, "fractional quantity"),
        (t["Valor Total"] <= 0, "non-positive value"),
    ]
    for failed, text in rules:  # the first reason found is kept
        reason = reason.mask((reason == "") & failed.fillna(False), text)

    dropped = t[reason != ""].assign(reason=reason[reason != ""])
    t = t[reason == ""].copy()
    t["Quantidade"] = t["Quantidade"].astype("int64")
    t["Valor Total"] = t["Valor Total"].round(4)
    t["Preco Unitario"] = (t["Valor Total"] / t["Quantidade"]).round(4)
    return t.reset_index(drop=True), dropped.reset_index(drop=True)


def load(path=SPREADSHEET):
    return transform(read_spreadsheet(path))[0]


def products_in_multiple_categories(table):
    n = table.groupby("Produto")["Categoria"].nunique()
    return sorted(n[n > 1].index)


def filter_rows(table, filters=None):
    """filters: {column: [values]}; an empty or missing list does not filter."""
    mask = pd.Series(True, index=table.index)
    for column, values in (filters or {}).items():
        if values:
            mask &= table[column].isin(values)
    return table[mask]


def measures(table):
    """The measures in fabric/measures.dax, in the context of the given table."""
    quantity = int(table["Quantidade"].sum())
    value = float(table["Valor Total"].sum())
    sales = len(table)
    return {
        "quantity": quantity,
        "value": value,
        "sales": sales,
        "avg_unit_price": value / quantity if quantity else None,
        "avg_sale_value": value / sales if sales else None,
    }


def group_by(table, by, filters=None):
    """One row per value of `by`, with the measures, the share of value and the rank.

    The share and the rank use the total under the given filters (ALLSELECTED in DAX):
    the filter on the axis itself is left out, as in a Power BI visual.
    """
    base = filter_rows(table, {k: v for k, v in (filters or {}).items() if k != by})
    g = base.groupby(by).agg(
        quantity=("Quantidade", "sum"), value=("Valor Total", "sum"), sales=("Valor Total", "size")
    )
    total = g["value"].sum()
    g["avg_unit_price"] = g["value"] / g["quantity"]
    g["value_share"] = g["value"] / total if total else np.nan
    g["rank"] = g["value"].rank(method="dense", ascending=False).astype(int)
    return g.sort_values(["value"], ascending=False)


def dashboard_data(table):
    """What the HTML dashboard receives: the category lists and the sales as short arrays."""
    lists = {c: sorted(table[c].unique()) for c in DIMENSIONS}
    rows = [
        [lists[c].index(r[c]) for c in DIMENSIONS] + [int(r["Quantidade"]), float(r["Valor Total"])]
        for _, r in table.iterrows()
    ]
    return {"dimensions": DIMENSIONS, "lists": lists, "rows": rows}
