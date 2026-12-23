"""Monta painel/index.html com a tabela tratada e o agregacao.js embutidos.

A página não busca nada na rede além dos dicionários de texto ao lado:
abre direto do disco e serve igual no GitHub Pages.
"""
import json
from pathlib import Path

import fluxo_vendas as fv

PASTA = Path(__file__).parent / "painel"


def montar(tabela=None):
    tabela = fv.carregar() if tabela is None else tabela
    modelo = (PASTA / "modelo.html").read_text(encoding="utf-8")
    agregacao = (PASTA / "agregacao.js").read_text(encoding="utf-8")
    dados = json.dumps(fv.dados_painel(tabela), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return modelo.replace("/*__AGREGACAO_JS__*/", agregacao).replace("/*__DADOS__*/null", dados)


def gerar():
    destino = PASTA / "index.html"
    destino.write_text(montar(), encoding="utf-8", newline="\n")
    return destino


if __name__ == "__main__":
    print(gerar())
