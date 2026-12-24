"""Records real USGS API responses in runs, the way a schedule would.

Each run sends two requests: the window of the last 24 hours (the course
notebook with its dates swapped for now - 1 day and now) and the incremental
request (everything updated since the previous run, deleted events included).
After the last run comes a check query, which serves as the "final state".

    python record_runs.py data/recording --runs 9 --interval 900

The JSON keys of the recorded files ("agora", "pedido", "status", "corpo") are
kept as in the committed recordings, which the notebook reads.
"""
import argparse
import gzip
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def request(params):
    r = requests.get(URL, params={"format": "geojson", **params}, timeout=300)
    return {"pedido": params, "status": r.status_code, "corpo": r.json() if r.ok else r.text}


def save(folder, name, content):
    with gzip.open(folder / f"{name}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(content, f)


def main():
    ap = argparse.ArgumentParser(description="Record USGS API responses in scheduled runs.")
    ap.add_argument("folder", type=Path, help="output folder for the .json.gz files")
    ap.add_argument("--runs", type=int, default=9, help="number of runs")
    ap.add_argument("--interval", type=int, default=900, help="seconds between runs")
    a = ap.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)

    start = datetime.now(timezone.utc).replace(microsecond=0)
    mark = start - timedelta(days=1)
    for n in range(a.runs):
        now = datetime.now(timezone.utc).replace(microsecond=0)
        window = request({"starttime": iso(now - timedelta(days=1)), "endtime": iso(now)})
        incr = request({"updatedafter": iso(mark), "starttime": "1900-01-01", "includedeleted": "true"})
        save(a.folder, f"{n:02d}_window", {"agora": iso(now), **window})
        save(a.folder, f"{n:02d}_incremental", {"agora": iso(now), **incr})
        mark = now
        print(iso(now), window["status"], incr["status"], flush=True)
        if n < a.runs - 1:
            time.sleep(a.interval)

    end = datetime.now(timezone.utc).replace(microsecond=0)
    final = request({"starttime": iso(start - timedelta(days=2)), "endtime": iso(end), "includedeleted": "true"})
    save(a.folder, "final", {"agora": iso(end), **final})
    print("final", iso(end), final["status"], flush=True)


if __name__ == "__main__":
    main()
