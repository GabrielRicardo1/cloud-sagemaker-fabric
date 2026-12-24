"""Grava respostas reais da API do USGS em rodadas, como um agendamento faria.

Em cada rodada saem dois pedidos: a janela das últimas 24 horas (o notebook do
curso com as datas trocadas por agora - 1 dia e agora) e o pedido incremental
(tudo que foi atualizado desde a rodada anterior, apagados inclusive). Depois da
última rodada sai uma consulta de conferência, que vale como "estado final".

    python gravar_rodadas.py dados/gravacao --rodadas 9 --intervalo 900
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


def pedir(params):
    r = requests.get(URL, params={"format": "geojson", **params}, timeout=300)
    return {"pedido": params, "status": r.status_code, "corpo": r.json() if r.ok else r.text}


def salvar(pasta, nome, conteudo):
    with gzip.open(pasta / f"{nome}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(conteudo, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pasta", type=Path)
    ap.add_argument("--rodadas", type=int, default=9)
    ap.add_argument("--intervalo", type=int, default=900)
    a = ap.parse_args()
    a.pasta.mkdir(parents=True, exist_ok=True)

    inicio = datetime.now(timezone.utc).replace(microsecond=0)
    marca = inicio - timedelta(days=1)
    for n in range(a.rodadas):
        agora = datetime.now(timezone.utc).replace(microsecond=0)
        janela = pedir({"starttime": iso(agora - timedelta(days=1)), "endtime": iso(agora)})
        incr = pedir({"updatedafter": iso(marca), "starttime": "1900-01-01", "includedeleted": "true"})
        salvar(a.pasta, f"{n:02d}_janela", {"agora": iso(agora), **janela})
        salvar(a.pasta, f"{n:02d}_incremental", {"agora": iso(agora), **incr})
        marca = agora
        print(iso(agora), janela["status"], incr["status"], flush=True)
        if n < a.rodadas - 1:
            time.sleep(a.intervalo)

    fim = datetime.now(timezone.utc).replace(microsecond=0)
    final = pedir({"starttime": iso(inicio - timedelta(days=2)), "endtime": iso(fim), "includedeleted": "true"})
    salvar(a.pasta, "final", {"agora": iso(fim), **final})
    print("final", iso(fim), final["status"], flush=True)


if __name__ == "__main__":
    main()
