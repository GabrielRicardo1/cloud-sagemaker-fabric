import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import sales_analysis as sa
import sales_flow as sf
import build_sales_dashboard as build_dashboard

HERE = Path(__file__).parent
SPREADSHEET_SHA = "042099a3286f358c7a865a1a86343200cdc0a2e082defa0e72bd0c831d07a147"


def _node():
    found = shutil.which("node")
    if found:
        return found
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "node"
    candidates = sorted(local.glob("node-*/node.exe"))
    return str(candidates[-1]) if candidates else None


@pytest.fixture(scope="module")
def table():
    return sf.load()


def _raw(*rows):
    return pd.DataFrame([sf.COLUMNS, *rows], dtype=object)


def test_spreadsheet_is_the_course_file():
    assert hashlib.sha256(sf.SPREADSHEET.read_bytes()).hexdigest() == SPREADSHEET_SHA


def test_course_spreadsheet_passes_whole(table):
    raw = sf.read_spreadsheet()
    t, dropped = sf.transform(raw)
    assert len(t) == 100 and dropped.empty
    assert t["Quantidade"].sum() == 1160
    assert t["Valor Total"].sum() == pytest.approx(532973.21)
    assert sf.products_in_multiple_categories(t) == []


def test_texts_trimmed_and_bad_rows_dropped_with_reason():
    raw = _raw(
        ["  Roupas ", "Camisa", "Loja A", "Sul", 2, 100.0],
        ["Roupas", "", "Loja A", "Sul", 2, 100.0],
        ["Roupas", "Camisa", "Loja A", "Sul", "dois", 100.0],
        ["Roupas", "Camisa", "Loja A", "Sul", 0, 100.0],
        ["Roupas", "Camisa", "Loja A", "Sul", 1.5, 100.0],
        ["Roupas", "Camisa", "Loja A", "Sul", 3, -5.0],
        ["Roupas", "Camisa", "Loja A", None, 3, 50.0],
    )
    t, dropped = sf.transform(raw)
    assert t["Categoria"].tolist() == ["Roupas"]
    assert t["Preco Unitario"].tolist() == [50.0]
    assert dropped["reason"].tolist() == [
        "empty text", "empty or invalid number", "non-positive quantity",
        "fractional quantity", "non-positive value", "empty text",
    ]
    assert dropped["sheet_row"].tolist() == [3, 4, 5, 6, 7, 8]


def test_unit_price_with_four_decimal_places():
    t, _ = sf.transform(_raw(["A", "B", "C", "D", 3, 10.0]))
    assert t["Preco Unitario"].iloc[0] == 3.3333


def test_missing_column_is_an_error():
    raw = pd.DataFrame([["Categoria", "Produto"], ["A", "B"]], dtype=object)
    with pytest.raises(ValueError, match="missing"):
        sf.transform(raw)


def test_measures_and_share_ignore_the_filter_on_the_axis_itself(table):
    m = sf.measures(table)
    assert m["avg_unit_price"] == pytest.approx(532973.21 / 1160)
    filters = {"Regiao": ["Sul"], "Categoria": ["Roupas"]}
    g = sf.group_by(table, "Categoria", filters)
    south = table[table.Regiao == "Sul"]
    assert len(g) == south.Categoria.nunique()
    assert g["value_share"].sum() == pytest.approx(1)
    assert g.loc["Roupas", "value"] == pytest.approx(south[south.Categoria == "Roupas"]["Valor Total"].sum())
    assert g["rank"].tolist() == list(range(1, len(g) + 1))


def test_dense_rank_on_ties():
    t, _ = sf.transform(_raw(
        ["A", "p", "L1", "R", 1, 10.0], ["B", "p", "L2", "R", 1, 10.0], ["C", "p", "L3", "R", 1, 5.0],
    ))
    assert sorted(sf.group_by(t, "Categoria")["rank"]) == [1, 1, 2]


FILTER_CASES = [
    {},
    {"Regiao": ["Sul"]},
    {"Regiao": ["Norte", "Nordeste"], "Categoria": ["Roupas"]},
    {"Loja": ["Loja B"], "Categoria": ["Móveis", "Brinquedos"]},
    {"Regiao": ["Sul"], "Loja": ["Loja C"], "Categoria": ["Eletrônicos"]},
]


@pytest.mark.skipif(_node() is None, reason="Node not found")
def test_js_dashboard_does_the_same_math(table):
    data = sf.dashboard_data(table)
    lists = data["lists"]
    cases = [{c: [lists[c].index(v) for v in vs] for c, vs in f.items()} for f in FILTER_CASES]
    script = f"""
    const A = require({json.dumps(str(HERE / 'dashboard' / 'aggregation.js'))});
    const data = {json.dumps(data)};
    const cases = {json.dumps(cases)};
    const r = cases.map((f) => ({{
      measures: A.measures(A.filterRows(data.rows, f)),
      groups: Object.fromEntries(['Categoria', 'Loja', 'Regiao'].map((c) => [c, A.groupBy(data.rows, c, f)])),
    }}));
    console.log(JSON.stringify(r));
    """
    js = json.loads(subprocess.run([_node(), "-e", script], capture_output=True, text=True, check=True).stdout)
    for filters, r in zip(FILTER_CASES, js):
        py = sf.measures(sf.filter_rows(table, filters))
        assert r["measures"]["quantity"] == py["quantity"]
        assert r["measures"]["value"] == pytest.approx(py["value"], rel=1e-12)
        for column, groups in r["groups"].items():
            g = sf.group_by(table, column, filters)
            assert [lists[column][x["key"]] for x in groups] == g.index.tolist()
            for x, (_, row) in zip(groups, g.iterrows()):
                assert x["value"] == pytest.approx(row["value"], rel=1e-12)
                assert x["value_share"] == pytest.approx(row["value_share"], rel=1e-12)
                assert x["rank"] == row["rank"]


@pytest.mark.skipif(_node() is None, reason="Node not found")
def test_dashboard_texts():
    r = subprocess.run([_node(), "--test", str(HERE / "dashboard" / "i18n.test.mjs")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_published_dashboard_is_up_to_date(table):
    assert (HERE / "dashboard" / "index.html").read_text(encoding="utf-8") == build_dashboard.build(table)


def test_spreadsheet_looks_randomly_generated(table):
    p = sa.generation_tests(table)
    assert all(v > 0.05 for v in p.values()), p
    assert table["Preco Unitario"].between(sa.PRICE_MIN, sa.PRICE_MAX).all()


def test_simulation_gives_every_group_the_same_chance():
    sim = sa.simulate_shares(n_sim=4000, seed=1)
    assert sim.sum(axis=1) == pytest.approx(1)
    assert sim.mean(axis=0) == pytest.approx([0.2] * 5, abs=0.01)


def test_chance_of_leading_sums_to_one(table):
    c = sa.chance_of_leading(table, "Categoria", n_boot=2000)
    assert c.sum() == pytest.approx(1)
    assert c.index[0] == "Roupas"
