import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import analise_vendas as av
import fluxo_vendas as fv
import gerar_painel_vendas as gerar_painel

AQUI = Path(__file__).parent
SHA_PLANILHA = "042099a3286f358c7a865a1a86343200cdc0a2e082defa0e72bd0c831d07a147"


def _node():
    achado = shutil.which("node")
    if achado:
        return achado
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "node"
    candidatos = sorted(local.glob("node-*/node.exe"))
    return str(candidatos[-1]) if candidatos else None


@pytest.fixture(scope="module")
def tabela():
    return fv.carregar()


def _bruto(*linhas):
    return pd.DataFrame([fv.COLUNAS, *linhas], dtype=object)


def test_planilha_e_a_do_material():
    assert hashlib.sha256(fv.PLANILHA.read_bytes()).hexdigest() == SHA_PLANILHA


def test_planilha_do_curso_passa_inteira(tabela):
    bruto = fv.ler_planilha()
    t, descartadas = fv.transformar(bruto)
    assert len(t) == 100 and descartadas.empty
    assert t["Quantidade"].sum() == 1160
    assert t["Valor Total"].sum() == pytest.approx(532973.21)
    assert fv.produtos_em_mais_de_uma_categoria(t) == []


def test_textos_aparados_e_linhas_ruins_descartadas_com_motivo():
    bruto = _bruto(
        ["  Roupas ", "Camisa", "Loja A", "Sul", 2, 100.0],
        ["Roupas", "", "Loja A", "Sul", 2, 100.0],
        ["Roupas", "Camisa", "Loja A", "Sul", "dois", 100.0],
        ["Roupas", "Camisa", "Loja A", "Sul", 0, 100.0],
        ["Roupas", "Camisa", "Loja A", "Sul", 1.5, 100.0],
        ["Roupas", "Camisa", "Loja A", "Sul", 3, -5.0],
        ["Roupas", "Camisa", "Loja A", None, 3, 50.0],
    )
    t, descartadas = fv.transformar(bruto)
    assert t["Categoria"].tolist() == ["Roupas"]
    assert t["Preco Unitario"].tolist() == [50.0]
    assert descartadas["motivo"].tolist() == [
        "texto vazio", "número vazio ou inválido", "quantidade não positiva",
        "quantidade fracionada", "valor não positivo", "texto vazio",
    ]
    assert descartadas["linha_planilha"].tolist() == [3, 4, 5, 6, 7, 8]


def test_preco_unitario_com_quatro_casas():
    t, _ = fv.transformar(_bruto(["A", "B", "C", "D", 3, 10.0]))
    assert t["Preco Unitario"].iloc[0] == 3.3333


def test_coluna_faltando_e_erro():
    bruto = pd.DataFrame([["Categoria", "Produto"], ["A", "B"]], dtype=object)
    with pytest.raises(ValueError, match="ausentes"):
        fv.transformar(bruto)


def test_medidas_e_participacao_ignoram_o_filtro_do_proprio_eixo(tabela):
    m = fv.medidas(tabela)
    assert m["preco_medio_unidade"] == pytest.approx(532973.21 / 1160)
    filtros = {"Regiao": ["Sul"], "Categoria": ["Roupas"]}
    g = fv.agrupar(tabela, "Categoria", filtros)
    sul = tabela[tabela.Regiao == "Sul"]
    assert len(g) == sul.Categoria.nunique()
    assert g["pct_valor"].sum() == pytest.approx(1)
    assert g.loc["Roupas", "valor"] == pytest.approx(sul[sul.Categoria == "Roupas"]["Valor Total"].sum())
    assert g["ranking"].tolist() == list(range(1, len(g) + 1))


def test_ranking_denso_em_empate():
    t, _ = fv.transformar(_bruto(
        ["A", "p", "L1", "R", 1, 10.0], ["B", "p", "L2", "R", 1, 10.0], ["C", "p", "L3", "R", 1, 5.0],
    ))
    assert sorted(fv.agrupar(t, "Categoria")["ranking"]) == [1, 1, 2]


CASOS_FILTRO = [
    {},
    {"Regiao": ["Sul"]},
    {"Regiao": ["Norte", "Nordeste"], "Categoria": ["Roupas"]},
    {"Loja": ["Loja B"], "Categoria": ["Móveis", "Brinquedos"]},
    {"Regiao": ["Sul"], "Loja": ["Loja C"], "Categoria": ["Eletrônicos"]},
]


@pytest.mark.skipif(_node() is None, reason="Node não encontrado")
def test_painel_em_js_faz_a_mesma_conta(tabela):
    dados = fv.dados_painel(tabela)
    listas = dados["listas"]
    casos = [{c: [listas[c].index(v) for v in vs] for c, vs in f.items()} for f in CASOS_FILTRO]
    script = f"""
    const A = require({json.dumps(str(AQUI / 'painel' / 'agregacao.js'))});
    const dados = {json.dumps(dados)};
    const casos = {json.dumps(casos)};
    const r = casos.map((f) => ({{
      medidas: A.medidas(A.filtrar(dados.linhas, f)),
      grupos: Object.fromEntries(['Categoria', 'Loja', 'Regiao'].map((c) => [c, A.agrupar(dados.linhas, c, f)])),
    }}));
    console.log(JSON.stringify(r));
    """
    js = json.loads(subprocess.run([_node(), "-e", script], capture_output=True, text=True, check=True).stdout)
    for filtros, r in zip(CASOS_FILTRO, js):
        py = fv.medidas(fv.filtrar(tabela, filtros))
        assert r["medidas"]["quantidade"] == py["quantidade"]
        assert r["medidas"]["valor"] == pytest.approx(py["valor"], rel=1e-12)
        for coluna, grupos in r["grupos"].items():
            g = fv.agrupar(tabela, coluna, filtros)
            assert [listas[coluna][x["chave"]] for x in grupos] == g.index.tolist()
            for x, (_, linha) in zip(grupos, g.iterrows()):
                assert x["valor"] == pytest.approx(linha["valor"], rel=1e-12)
                assert x["pct_valor"] == pytest.approx(linha["pct_valor"], rel=1e-12)
                assert x["ranking"] == linha["ranking"]


@pytest.mark.skipif(_node() is None, reason="Node não encontrado")
def test_textos_do_painel():
    r = subprocess.run([_node(), "--test", str(AQUI / "painel" / "i18n.test.mjs")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_painel_publicado_esta_em_dia(tabela):
    assert (AQUI / "painel" / "index.html").read_text(encoding="utf-8") == gerar_painel.montar(tabela)


def test_planilha_tem_cara_de_sorteio(tabela):
    p = av.testes_de_geracao(tabela)
    assert all(v > 0.05 for v in p.values()), p
    assert tabela["Preco Unitario"].between(av.PRECO_MIN, av.PRECO_MAX).all()


def test_simulacao_da_a_mesma_chance_a_todo_grupo():
    sim = av.simular_participacoes(n_sim=4000, semente=1)
    assert sim.sum(axis=1) == pytest.approx(1)
    assert sim.mean(axis=0) == pytest.approx([0.2] * 5, abs=0.01)


def test_chance_de_liderar_soma_um(tabela):
    c = av.chance_de_liderar(tabela, "Categoria", n_boot=2000)
    assert c.sum() == pytest.approx(1)
    assert c.index[0] == "Roupas"
