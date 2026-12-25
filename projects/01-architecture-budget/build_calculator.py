"""Builds calculator/index.html with the prices, the scenarios and cost.js embedded.

The page fetches nothing from other sites, only the text dictionaries and the
fonts next to it: it opens straight from disk and works the same on GitHub Pages.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
FOLDER = HERE / "calculator"


def build():
    prices = json.loads((HERE / "data" / "aws_prices.json").read_text(encoding="utf-8"))
    scenarios = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    template = (FOLDER / "template.html").read_text(encoding="utf-8")
    cost = (FOLDER / "cost.js").read_text(encoding="utf-8")
    js = lambda obj: json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (template.replace("/*__COST_JS__*/", cost)
                    .replace("/*__PRICES__*/null", js(prices))
                    .replace("/*__SCENARIOS__*/null", js(scenarios)))
    (FOLDER / "index.html").write_text(html, encoding="utf-8")
    return FOLDER / "index.html"


if __name__ == "__main__":
    print(build())
