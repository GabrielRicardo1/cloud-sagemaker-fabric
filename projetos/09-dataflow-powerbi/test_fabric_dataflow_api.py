import json

import pytest

import fabric_dataflow_api as api

WS = "11111111-1111-1111-1111-111111111111"
DF = "22222222-2222-2222-2222-222222222222"


class Resposta:
    def __init__(self, status, corpo=None, cabecalhos=None):
        self.status = status
        self._corpo = json.dumps(corpo or {}).encode("utf-8")
        self.headers = cabecalhos or {}

    def read(self):
        return self._corpo

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class ServidorFalso:
    def __init__(self, *respostas):
        self.respostas = list(respostas)
        self.pedidos = []

    def __call__(self, req):
        self.pedidos.append(req)
        return self.respostas.pop(0)


def test_executar_monta_o_post_e_devolve_o_location():
    srv = ServidorFalso(Resposta(202, cabecalhos={"Location": "https://x/jobs/instances/abc", "Retry-After": "60"}))
    assert api.executar(WS, DF, "tok", abrir=srv) == "https://x/jobs/instances/abc"
    req = srv.pedidos[0]
    assert req.get_method() == "POST"
    assert req.full_url == f"https://api.fabric.microsoft.com/v1/workspaces/{WS}/dataflows/{DF}/jobs/execute/instances"
    assert req.get_header("Authorization") == "Bearer tok"
    assert req.data is None


def test_executar_com_aplicar_alteracoes_manda_o_corpo():
    srv = ServidorFalso(Resposta(202, cabecalhos={"Location": "u"}))
    api.executar(WS, DF, "tok", aplicar_alteracoes=True, abrir=srv)
    assert json.loads(srv.pedidos[0].data) == {"executionData": {"executeOption": "ApplyChangesIfNeeded"}}


def test_executar_recusa_status_inesperado():
    with pytest.raises(RuntimeError):
        api.executar(WS, DF, "tok", abrir=ServidorFalso(Resposta(200)))


def test_agenda_diaria():
    corpo = api.corpo_agenda_diaria(["12:00", "06:00", "06:00"], "2027-01-04T00:00:00", "2027-12-31T23:59:00")
    assert corpo["configuration"]["times"] == ["06:00", "12:00"]
    assert corpo["configuration"]["type"] == "Daily"
    srv = ServidorFalso(Resposta(201, corpo={"id": "s1", "enabled": True}))
    assert api.agendar(WS, DF, "tok", corpo, abrir=srv)["id"] == "s1"
    assert srv.pedidos[0].full_url.endswith(f"/dataflows/{DF}/jobs/execute/schedules")
    assert srv.pedidos[0].get_header("Content-type") == "application/json"


@pytest.mark.parametrize("horarios, inicio", [
    ([], "2027-01-04T00:00:00"),
    ([f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 20, 40)], "2027-01-04T00:00:00"),
    (["6:00"], "2027-01-04T00:00:00"),
    (["24:00"], "2027-01-04T00:00:00"),
    (["06:00"], "2027-01-04T00:00:00Z"),
])
def test_agenda_invalida(horarios, inicio):
    with pytest.raises(ValueError):
        api.corpo_agenda_diaria(horarios, inicio, "2027-12-31T23:59:00")


def test_acompanhar_espera_o_retry_after_ate_terminar():
    srv = ServidorFalso(
        Resposta(200, {"status": "NotStarted"}, {"Retry-After": "5"}),
        Resposta(200, {"status": "InProgress"}, {}),
        Resposta(200, {"status": "Completed", "id": "abc"}),
    )
    esperas = []
    final = api.acompanhar("https://x/jobs/instances/abc", "tok", abrir=srv, esperar=esperas.append, intervalo=30)
    assert final["status"] == "Completed"
    assert esperas == [5, 30]
    assert all(p.get_method() == "GET" for p in srv.pedidos)


def test_acompanhar_desiste_no_limite():
    srv = ServidorFalso(*[Resposta(200, {"status": "InProgress"}) for _ in range(3)])
    with pytest.raises(TimeoutError):
        api.acompanhar("https://x/jobs/instances/abc", "tok", abrir=srv, esperar=lambda s: None, limite=3)
