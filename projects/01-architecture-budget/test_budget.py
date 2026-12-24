import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import budget as b
import prices

HERE = Path(__file__).parent
TABLE = b.load_prices()


def _node():
    found = shutil.which("node")
    if found:
        return found
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "node"
    candidates = sorted(local.glob("node-*/node.exe"))
    return str(candidates[-1]) if candidates else None


def test_tiers_charge_each_part_at_its_own_price():
    tiers = [[0, 51200, 0.023], [51200, 512000, 0.022], [512000, None, 0.021]]
    assert b.tiered_cost(tiers, 0) == 0
    assert b.tiered_cost(tiers, 100) == pytest.approx(2.3)
    assert b.tiered_cost(tiers, 60000) == pytest.approx(51200 * 0.023 + 8800 * 0.022)
    assert b.tiered_cost(tiers, 600000) == pytest.approx(51200 * 0.023 + 460800 * 0.022 + 88000 * 0.021)


def test_find_accepts_usagetype_without_prefix_and_rejects_ambiguity():
    offer = {
        "products": {
            "A": {"attributes": {"usagetype": "Request"}},
            "B": {"attributes": {"usagetype": "SAE1-Request"}},
        },
        "terms": {"OnDemand": {
            "A": {"t": {"priceDimensions": {"d": {"unit": "Requests", "pricePerUnit": {"USD": "0.2"}, "description": "x"}}}},
            "B": {"t": {"priceDimensions": {"d": {"unit": "Requests", "pricePerUnit": {"USD": "0.3"}, "description": "y"}}}},
        }},
    }
    assert prices.find(offer, "Request", "USE1")[0] == "A"
    with pytest.raises(ValueError):
        prices.find(offer, "Request", "SAE1")  # both match and have different prices


def test_prices_cover_both_regions_and_only_bedrock_is_missing_in_sao_paulo():
    missing = {k for k, v in TABLE["itens"].items() if v.get("sa-east-1") is None}
    assert missing == {"bedrock_llama70_in", "bedrock_llama70_out"}
    assert all(v.get("us-east-1") for v in TABLE["itens"].values())


def test_line_matches_the_hand_calculation():
    df = b.estimate("pequena", table=TABLE).set_index("item")
    glue = TABLE["itens"]["glue_etl"]["us-east-1"]["faixas"][0][2]
    assert df.loc["Job de extração do PostgreSQL para Parquet", "custo_usd"] == pytest.approx(5 * 0.25 * 30 * glue)
    qs = TABLE["itens"]["qs_author"]["us-east-1"]["faixas"][0][2]
    assert df.loc["Autores", "custo_usd"] == pytest.approx(4 * qs)


def test_override_changes_only_what_depends_on_the_assumption():
    base = b.estimate("media", table=TABLE)
    double = b.estimate("media", table=TABLE, overrides={"instancias_endpoint": 4})
    diff = (double.custo_usd - base.custo_usd).round(6)
    assert (diff != 0).sum() == 1
    assert diff.sum() == pytest.approx(base.set_index("item").loc["Endpoint em tempo real (ml.m5.xlarge)", "custo_usd"])


def test_unknown_assumption_raises():
    with pytest.raises(KeyError):
        b.estimate("pequena", table=TABLE, overrides={"gpu": 8})


def test_savings_plan_only_lowers_sagemaker():
    od = b.estimate("media", table=TABLE)
    sp = b.estimate("media", table=TABLE, commitment="3yr")
    changed = od.custo_usd.round(6) != sp.custo_usd.round(6)
    assert set(od.servico[changed]) == {"Amazon SageMaker"}
    assert (sp.custo_usd[changed] < od.custo_usd[changed]).all()


def test_total_is_nan_when_a_service_is_missing_in_the_region():
    assert math.isnan(b.total("grande", region="sa-east-1", table=TABLE, overrides={"hospedagem": "bedrock"}))
    assert math.isfinite(b.total("grande", region="sa-east-1", table=TABLE))


def test_option_swaps_endpoint_for_bedrock():
    ep = b.estimate("grande", table=TABLE)
    bd = b.estimate("grande", table=TABLE, overrides={"hospedagem": "bedrock"})
    assert "Amazon Bedrock" not in set(ep.servico)
    assert not bd.item.str.startswith("Endpoint").any()


def test_breakeven_equalizes_both_costs():
    n = b.llm_breakeven(table=TABLE)
    c = b.llm_cost(n, table=TABLE)
    assert c["endpoint"] == pytest.approx(c["bedrock"], rel=1e-9)


def test_breakeven_throughput_does_not_depend_on_instance_count():
    one = b.breakeven_throughput(table=TABLE, overrides={"instancias_endpoint": 1})
    four = b.breakeven_throughput(table=TABLE, overrides={"instancias_endpoint": 4})
    assert one == pytest.approx(four)


def test_sensitivity_merges_assumptions_that_multiply_together():
    s = b.sensitivity("media", table=TABLE)
    redshift = s[s.params.apply(lambda p: "rpu_base" in p)].iloc[0]
    assert set(redshift.params) == {"rpu_base", "horas_redshift_dia", "dias_uteis"}


@pytest.mark.skipif(_node() is None, reason="Node not found")
@pytest.mark.parametrize("region", ["us-east-1", "sa-east-1"])
@pytest.mark.parametrize("commitment", list(b.COMMITMENTS))
def test_js_calculator_gives_the_same_total(region, commitment):
    cases = [(c, {}) for c in b.SCENARIOS] + [
        ("grande", {"hospedagem": "bedrock"}),
        ("media", {"eventos_dia_milhoes": 40, "instancias_endpoint": 3}),
        ("grande", {"quente_tb": 600}),  # goes past the second S3 tier
    ]
    script = f"""
    const C = require({json.dumps(str(HERE / 'calculator' / 'cost.js'))});
    const prices = require({json.dumps(str(HERE / 'data' / 'aws_prices.json'))});
    const cfg = require({json.dumps(str(HERE / 'scenarios.json'))});
    const cases = {json.dumps(cases)};
    const r = cases.map(([c, ov]) => C.estimate(cfg.cenarios[c], prices, "{region}", "{commitment}", ov));
    console.log(JSON.stringify(r.map((x) => x.lines.map((l) => l.cost))));
    """
    out = subprocess.run([_node(), "-e", script], capture_output=True, text=True, check=True).stdout
    js = json.loads(out)  # JS NaN becomes null
    for (scen, ov), js_costs in zip(cases, js):
        py = b.estimate(scen, region=region, commitment=commitment, overrides=ov, table=TABLE).custo_usd.tolist()
        assert len(py) == len(js_costs)
        for x, y in zip(py, js_costs):
            assert (math.isnan(x) and (y is None or math.isnan(y))) or x == pytest.approx(y, rel=1e-12)
