"""Builds dashboard/index.html with the clean table and aggregation.js embedded.

The page fetches nothing from the network besides the text dictionaries and the fonts next to it:
it opens straight from disk and works the same on GitHub Pages.
"""
import json
from pathlib import Path

import sales_flow as sf

FOLDER = Path(__file__).parent / "dashboard"


def build(table=None):
    table = sf.load() if table is None else table
    template = (FOLDER / "template.html").read_text(encoding="utf-8")
    aggregation = (FOLDER / "aggregation.js").read_text(encoding="utf-8")
    data = json.dumps(sf.dashboard_data(table), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return template.replace("/*__AGGREGATION_JS__*/", aggregation).replace("/*__DATA__*/null", data)


def generate():
    target = FOLDER / "index.html"
    target.write_text(build(), encoding="utf-8", newline="\n")
    return target


if __name__ == "__main__":
    print(generate())
