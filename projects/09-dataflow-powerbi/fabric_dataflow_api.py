"""Refresh sob demanda e agendamento do Dataflow Gen2 pela API REST do Fabric.

Escrito a partir da documentação (Dataflow, Background Jobs, versão preview em
dez/2026) e nunca rodado contra o serviço: não tenho tenant do Fabric. Os testes
conferem só as requisições montadas, com um servidor falso.

Token de usuário, por exemplo:
    az account get-access-token --resource https://api.fabric.microsoft.com --query accessToken -o tsv
A página da API lista service principal como "não suportado" para estas duas
chamadas, então o refresh agendado fica no nome de um usuário (no curso, a conta
de serviço criada só para isso).
"""
import json
import os
import re
import sys
import time
import urllib.request

BASE = "https://api.fabric.microsoft.com/v1"
FINAIS = {"Completed", "Failed", "Cancelled", "Deduped"}
MAX_HORARIOS_DIA = 48  # limite de refresh agendado por dia do Dataflow Gen2


def _requisicao(metodo, url, token, corpo=None):
    dados = None if corpo is None else json.dumps(corpo).encode("utf-8")
    req = urllib.request.Request(url, data=dados, method=metodo)
    req.add_header("Authorization", f"Bearer {token}")
    if dados is not None:
        req.add_header("Content-Type", "application/json")
    return req


def _url_job(workspace_id, dataflow_id, recurso):
    return f"{BASE}/workspaces/{workspace_id}/dataflows/{dataflow_id}/jobs/execute/{recurso}"


def executar(workspace_id, dataflow_id, token, aplicar_alteracoes=False, abrir=urllib.request.urlopen):
    """Dispara um refresh e devolve a URL da execução (cabeçalho Location da resposta 202)."""
    corpo = {"executionData": {"executeOption": "ApplyChangesIfNeeded"}} if aplicar_alteracoes else None
    req = _requisicao("POST", _url_job(workspace_id, dataflow_id, "instances"), token, corpo)
    with abrir(req) as resp:
        if resp.status != 202:
            raise RuntimeError(f"esperava 202, veio {resp.status}")
        return resp.headers["Location"]


def corpo_agenda_diaria(horarios, inicio, fim, fuso="E. South America Standard Time"):
    """Agenda do tipo Daily. Datas em 'AAAA-MM-DDTHH:mm:ss' no fuso informado (sem Z)."""
    if not horarios or len(horarios) > MAX_HORARIOS_DIA:
        raise ValueError(f"entre 1 e {MAX_HORARIOS_DIA} horários por dia")
    for h in horarios:
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", h):
            raise ValueError(f"horário fora do formato hh:mm: {h}")
    for d in (inicio, fim):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", d):
            raise ValueError(f"data fora do formato AAAA-MM-DDTHH:mm:ss: {d}")
    return {
        "enabled": True,
        "configuration": {
            "type": "Daily",
            "times": sorted(set(horarios)),
            "startDateTime": inicio,
            "endDateTime": fim,
            "localTimeZoneId": fuso,
        },
    }


def agendar(workspace_id, dataflow_id, token, corpo, abrir=urllib.request.urlopen):
    """Cria a agenda (resposta 201) e devolve o JSON dela."""
    req = _requisicao("POST", _url_job(workspace_id, dataflow_id, "schedules"), token, corpo)
    with abrir(req) as resp:
        if resp.status != 201:
            raise RuntimeError(f"esperava 201, veio {resp.status}")
        return json.loads(resp.read().decode("utf-8"))


def acompanhar(url_execucao, token, abrir=urllib.request.urlopen, esperar=time.sleep, intervalo=30, limite=120):
    """Consulta a execução até ela terminar; devolve o JSON final."""
    for _ in range(limite):
        with abrir(_requisicao("GET", url_execucao, token)) as resp:
            estado = json.loads(resp.read().decode("utf-8"))
        if estado.get("status") in FINAIS:
            return estado
        esperar(int(resp.headers.get("Retry-After") or intervalo))
    raise TimeoutError(f"execução não terminou depois de {limite} consultas")


if __name__ == "__main__":
    # python fabric_dataflow_api.py <workspace_id> <dataflow_id>   (token em FABRIC_TOKEN)
    ws, df = sys.argv[1:3]
    tok = os.environ["FABRIC_TOKEN"]
    url = executar(ws, df, tok)
    print(url)
    print(json.dumps(acompanhar(url, tok), indent=2))
