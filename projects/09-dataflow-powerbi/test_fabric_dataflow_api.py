import json

import pytest

import fabric_dataflow_api as api

WS = "11111111-1111-1111-1111-111111111111"
DF = "22222222-2222-2222-2222-222222222222"


class Response:
    def __init__(self, status, body=None, headers=None):
        self.status = status
        self._body = json.dumps(body or {}).encode("utf-8")
        self.headers = headers or {}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeServer:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, req):
        self.requests.append(req)
        return self.responses.pop(0)


def test_execute_builds_the_post_and_returns_the_location():
    srv = FakeServer(Response(202, headers={"Location": "https://x/jobs/instances/abc", "Retry-After": "60"}))
    assert api.execute(WS, DF, "tok", opener=srv) == "https://x/jobs/instances/abc"
    req = srv.requests[0]
    assert req.get_method() == "POST"
    assert req.full_url == f"https://api.fabric.microsoft.com/v1/workspaces/{WS}/dataflows/{DF}/jobs/execute/instances"
    assert req.get_header("Authorization") == "Bearer tok"
    assert req.data is None


def test_execute_with_apply_changes_sends_the_body():
    srv = FakeServer(Response(202, headers={"Location": "u"}))
    api.execute(WS, DF, "tok", apply_changes=True, opener=srv)
    assert json.loads(srv.requests[0].data) == {"executionData": {"executeOption": "ApplyChangesIfNeeded"}}


def test_execute_rejects_unexpected_status():
    with pytest.raises(RuntimeError):
        api.execute(WS, DF, "tok", opener=FakeServer(Response(200)))


def test_daily_schedule():
    body = api.daily_schedule_body(["12:00", "06:00", "06:00"], "2027-01-04T00:00:00", "2027-12-31T23:59:00")
    assert body["configuration"]["times"] == ["06:00", "12:00"]
    assert body["configuration"]["type"] == "Daily"
    srv = FakeServer(Response(201, body={"id": "s1", "enabled": True}))
    assert api.create_schedule(WS, DF, "tok", body, opener=srv)["id"] == "s1"
    assert srv.requests[0].full_url.endswith(f"/dataflows/{DF}/jobs/execute/schedules")
    assert srv.requests[0].get_header("Content-type") == "application/json"


@pytest.mark.parametrize("times, start", [
    ([], "2027-01-04T00:00:00"),
    ([f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 20, 40)], "2027-01-04T00:00:00"),
    (["6:00"], "2027-01-04T00:00:00"),
    (["24:00"], "2027-01-04T00:00:00"),
    (["06:00"], "2027-01-04T00:00:00Z"),
])
def test_invalid_schedule(times, start):
    with pytest.raises(ValueError):
        api.daily_schedule_body(times, start, "2027-12-31T23:59:00")


def test_wait_for_job_honors_retry_after_until_done():
    srv = FakeServer(
        Response(200, {"status": "NotStarted"}, {"Retry-After": "5"}),
        Response(200, {"status": "InProgress"}, {}),
        Response(200, {"status": "Completed", "id": "abc"}),
    )
    waits = []
    final = api.wait_for_job("https://x/jobs/instances/abc", "tok", opener=srv, sleep=waits.append, interval=30)
    assert final["status"] == "Completed"
    assert waits == [5, 30]
    assert all(p.get_method() == "GET" for p in srv.requests)


def test_wait_for_job_gives_up_at_the_limit():
    srv = FakeServer(*[Response(200, {"status": "InProgress"}) for _ in range(3)])
    with pytest.raises(TimeoutError):
        api.wait_for_job("https://x/jobs/instances/abc", "tok", opener=srv, sleep=lambda s: None, limit=3)
