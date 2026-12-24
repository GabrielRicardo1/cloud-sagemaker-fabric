"""Monta calculadora/index.html com os preços, os cenários e o custo.js embutidos.

A página fica num arquivo só, sem buscar nada na rede: abre direto do disco
e serve igual no GitHub Pages.
"""
import json
from pathlib import Path

AQUI = Path(__file__).parent
PASTA = AQUI / "calculadora"


def gerar():
    precos = json.loads((AQUI / "dados" / "precos_aws.json").read_text(encoding="utf-8"))
    cenarios = json.loads((AQUI / "cenarios.json").read_text(encoding="utf-8"))
    modelo = (PASTA / "modelo.html").read_text(encoding="utf-8")
    custo = (PASTA / "custo.js").read_text(encoding="utf-8")
    js = lambda obj: json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (modelo.replace("/*__CUSTO_JS__*/", custo)
                  .replace("/*__PRECOS__*/null", js(precos))
                  .replace("/*__CENARIOS__*/null", js(cenarios)))
    (PASTA / "index.html").write_text(html, encoding="utf-8")
    return PASTA / "index.html"


if __name__ == "__main__":
    print(gerar())
