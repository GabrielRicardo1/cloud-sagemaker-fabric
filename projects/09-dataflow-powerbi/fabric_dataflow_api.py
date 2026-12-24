"""On-demand refresh and scheduling of the Dataflow Gen2 through the Fabric REST API.

Written from the documentation (Dataflow and Background Jobs APIs, preview version as of
Dec 2026) and never run against the service: I do not have a Fabric tenant. The tests
check only the requests that are built, using a fake server.

User token, for example:
    az account get-access-token --resource https://api.fabric.microsoft.com --query accessToken -o tsv
The API page lists service principals as "not supported" for these two calls, so the
scheduled refresh runs under a user identity (in the course, the service account
created just for this).
"""
import json
import os
import re
import sys
import time
import urllib.request

BASE = "https://api.fabric.microsoft.com/v1"
TERMINAL_STATES = {"Completed", "Failed", "Cancelled", "Deduped"}
MAX_TIMES_PER_DAY = 48  # Dataflow Gen2 limit on scheduled refreshes per day


def _request(method, url, token, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    return req


def _job_url(workspace_id, dataflow_id, resource):
    return f"{BASE}/workspaces/{workspace_id}/dataflows/{dataflow_id}/jobs/execute/{resource}"


def execute(workspace_id, dataflow_id, token, apply_changes=False, opener=urllib.request.urlopen):
    """Triggers a refresh and returns the job instance URL (Location header of the 202 response)."""
    body = {"executionData": {"executeOption": "ApplyChangesIfNeeded"}} if apply_changes else None
    req = _request("POST", _job_url(workspace_id, dataflow_id, "instances"), token, body)
    with opener(req) as resp:
        if resp.status != 202:
            raise RuntimeError(f"expected 202, got {resp.status}")
        return resp.headers["Location"]


def daily_schedule_body(times, start, end, time_zone="E. South America Standard Time"):
    """Daily schedule. Dates as 'YYYY-MM-DDTHH:mm:ss' in the given time zone (no Z)."""
    if not times or len(times) > MAX_TIMES_PER_DAY:
        raise ValueError(f"between 1 and {MAX_TIMES_PER_DAY} times per day")
    for h in times:
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", h):
            raise ValueError(f"time not in hh:mm format: {h}")
    for d in (start, end):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", d):
            raise ValueError(f"date not in YYYY-MM-DDTHH:mm:ss format: {d}")
    return {
        "enabled": True,
        "configuration": {
            "type": "Daily",
            "times": sorted(set(times)),
            "startDateTime": start,
            "endDateTime": end,
            "localTimeZoneId": time_zone,
        },
    }


def create_schedule(workspace_id, dataflow_id, token, body, opener=urllib.request.urlopen):
    """Creates the schedule (201 response) and returns its JSON."""
    req = _request("POST", _job_url(workspace_id, dataflow_id, "schedules"), token, body)
    with opener(req) as resp:
        if resp.status != 201:
            raise RuntimeError(f"expected 201, got {resp.status}")
        return json.loads(resp.read().decode("utf-8"))


def wait_for_job(job_url, token, opener=urllib.request.urlopen, sleep=time.sleep, interval=30, limit=120):
    """Polls the job instance until it finishes; returns the final JSON."""
    for _ in range(limit):
        with opener(_request("GET", job_url, token)) as resp:
            state = json.loads(resp.read().decode("utf-8"))
        if state.get("status") in TERMINAL_STATES:
            return state
        sleep(int(resp.headers.get("Retry-After") or interval))
    raise TimeoutError(f"job did not finish after {limit} polls")


if __name__ == "__main__":
    # python fabric_dataflow_api.py <workspace_id> <dataflow_id>   (token in FABRIC_TOKEN)
    ws, df = sys.argv[1:3]
    tok = os.environ["FABRIC_TOKEN"]
    url = execute(ws, df, tok)
    print(url)
    print(json.dumps(wait_for_job(url, tok), indent=2))
