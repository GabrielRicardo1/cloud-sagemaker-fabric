import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import orcamento as o
import precos

AQUI = Path(__file__).parent
TABELA = o.carregar_precos()


def _node():
    achado = shutil.which("node")
    if achado:
        return achado
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "node"
    candidatos = sorted(local.glob("node-*/node.exe"))
    return str(candidatos[-1]) if candidatos else None


def test_faixas_cobra_cada_parte_no_seu_preco():
    faixas = [[0, 51200, 0.023], [51200, 512000, 0.022], [512000, None, 0.021]]
    assert o.custo_faixas(faixas, 0) == 0
    assert o.custo_faixas(faixas, 100) == pytest.approx(2.3)
    assert o.custo_faixas(faixas, 60000) == pytest.approx(51200 * 0.023 + 8800 * 0.022)
    assert o.custo_faixas(faixas, 600000) == pytest.approx(51200 * 0.023 + 460800 * 0.022 + 88000 * 0.021)


def test_achar_aceita_usagetype_sem_prefixo_e_recusa_ambiguidade():
    oferta = {
        "products": {
            "A": {"attributes": {"usagetype": "Request"}},
            "B": {"attributes": {"usagetype": "SAE1-Request"}},
        },
        "terms": {"OnDemand": {
            "A": {"t": {"priceDimensions": {"d": {"unit": "Requests", "pricePerUnit": {"USD": "0.2"}, "description": "x"}}}},
            "B": {"t": {"priceDimensions": {"d": {"unit": "Requests", "pricePerUnit": {"USD": "0.3"}, "description": "y"}}}},
        }},
    }
    assert precos.achar(oferta, "Request", "USE1")[0] == "A"
    with pytest.raises(ValueError):
        precos.achar(oferta, "Request", "SAE1")  # os dois casam e têm preços diferentes


def test_precos_tem_as_duas_regioes_e_so_o_bedrock_falta_em_sao_paulo():
    faltando = {k for k, v in TABELA["itens"].items() if v.get("sa-east-1") is None}
    assert faltando == {"bedrock_llama70_in", "bedrock_llama70_out"}
    assert all(v.get("us-east-1") for v in TABELA["itens"].values())


def test_linha_bate_com_a_conta_na_mao():
    df = o.orcar("pequena", tabela=TABELA).set_index("item")
    glue = TABELA["itens"]["glue_etl"]["us-east-1"]["faixas"][0][2]
    assert df.loc["Job de extração do PostgreSQL para Parquet", "custo_usd"] == pytest.approx(5 * 0.25 * 30 * glue)
    qs = TABELA["itens"]["qs_author"]["us-east-1"]["faixas"][0][2]
    assert df.loc["Autores", "custo_usd"] == pytest.approx(4 * qs)


def test_ajuste_muda_so_o_que_depende_da_premissa():
    base = o.orcar("media", tabela=TABELA)
    dobro = o.orcar("media", tabela=TABELA, ajustes={"instancias_endpoint": 4})
    dif = (dobro.custo_usd - base.custo_usd).round(6)
    assert (dif != 0).sum() == 1
    assert dif.sum() == pytest.approx(base.set_index("item").loc["Endpoint em tempo real (ml.m5.xlarge)", "custo_usd"])


def test_premissa_inexistente_da_erro():
    with pytest.raises(KeyError):
        o.orcar("pequena", tabela=TABELA, ajustes={"gpu": 8})


def test_savings_plan_so_baixa_o_sagemaker():
    sd = o.orcar("media", tabela=TABELA)
    sp = o.orcar("media", tabela=TABELA, compromisso="3yr")
    mudou = sd.custo_usd.round(6) != sp.custo_usd.round(6)
    assert set(sd.servico[mudou]) == {"Amazon SageMaker"}
    assert (sp.custo_usd[mudou] < sd.custo_usd[mudou]).all()


def test_total_fica_nan_quando_falta_servico_na_regiao():
    assert math.isnan(o.total("grande", regiao="sa-east-1", tabela=TABELA, ajustes={"hospedagem": "bedrock"}))
    assert math.isfinite(o.total("grande", regiao="sa-east-1", tabela=TABELA))


def test_opcao_troca_endpoint_por_bedrock():
    ep = o.orcar("grande", tabela=TABELA)
    bd = o.orcar("grande", tabela=TABELA, ajustes={"hospedagem": "bedrock"})
    assert "Amazon Bedrock" not in set(ep.servico)
    assert not bd.item.str.startswith("Endpoint").any()


def test_equilibrio_iguala_os_dois_custos():
    n = o.equilibrio_llm(tabela=TABELA)
    c = o.custo_llm(n, tabela=TABELA)
    assert c["endpoint"] == pytest.approx(c["bedrock"], rel=1e-9)


def test_vazao_de_equilibrio_nao_depende_do_numero_de_instancias():
    um = o.vazao_equilibrio(tabela=TABELA, ajustes={"instancias_endpoint": 1})
    quatro = o.vazao_equilibrio(tabela=TABELA, ajustes={"instancias_endpoint": 4})
    assert um == pytest.approx(quatro)


def test_sensibilidade_junta_premissas_que_se_multiplicam():
    s = o.sensibilidade("media", tabela=TABELA)
    redshift = s[s.params.apply(lambda p: "rpu_base" in p)].iloc[0]
    assert set(redshift.params) == {"rpu_base", "horas_redshift_dia", "dias_uteis"}


@pytest.mark.skipif(_node() is None, reason="Node não encontrado")
@pytest.mark.parametrize("regiao", ["us-east-1", "sa-east-1"])
@pytest.mark.parametrize("compromisso", list(o.COMPROMISSOS))
def test_calculadora_em_js_da_o_mesmo_total(regiao, compromisso):
    casos = [(c, {}) for c in o.CENARIOS] + [
        ("grande", {"hospedagem": "bedrock"}),
        ("media", {"eventos_dia_milhoes": 40, "instancias_endpoint": 3}),
        ("grande", {"quente_tb": 600}),  # passa da segunda faixa do S3
    ]
    script = f"""
    const C = require({json.dumps(str(AQUI / 'calculadora' / 'custo.js'))});
    const precos = require({json.dumps(str(AQUI / 'dados' / 'precos_aws.json'))});
    const cfg = require({json.dumps(str(AQUI / 'cenarios.json'))});
    const casos = {json.dumps(casos)};
    const r = casos.map(([c, aj]) => C.orcar(cfg.cenarios[c], precos, "{regiao}", "{compromisso}", aj));
    console.log(JSON.stringify(r.map((x) => x.linhas.map((l) => l.custo))));
    """
    saida = subprocess.run([_node(), "-e", script], capture_output=True, text=True, check=True).stdout
    js = json.loads(saida)  # NaN do JS vira null
    for (cen, aj), custos_js in zip(casos, js):
        py = o.orcar(cen, regiao=regiao, compromisso=compromisso, ajustes=aj, tabela=TABELA).custo_usd.tolist()
        assert len(py) == len(custos_js)
        for a, b in zip(py, custos_js):
            assert (math.isnan(a) and (b is None or math.isnan(b))) or a == pytest.approx(b, rel=1e-12)
