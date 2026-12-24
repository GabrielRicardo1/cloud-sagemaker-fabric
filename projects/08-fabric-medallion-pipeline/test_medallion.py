import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from medallion import (ApiError, aliases, flatten, incremental_request, query_api, read_table, run,
                       run_course, sig_class, watermark)

HERE = Path(__file__).parent
T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def ms(t):
    return int(t.timestamp() * 1000)


def event(id_, hours, mag=2.0, updated=None, status="reviewed", ids=None, kind="earthquake"):
    t = T0 + timedelta(hours=hours)
    return {"type": "Feature", "id": id_,
            "geometry": {"type": "Point", "coordinates": [-150.0, 61.0, 12.5]},
            "properties": {"mag": mag, "place": "x", "time": ms(t),
                           "updated": ms(updated or t + timedelta(minutes=5)),
                           "status": status, "sig": int(round(mag * 100 * mag / 6.5)), "net": id_[:2],
                           "ids": ids or f",{id_},", "magType": "ml", "type": kind,
                           "title": f"M {mag} - x"}}


class Response:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.text = body if isinstance(body, str) else json.dumps(body)
        self.ok = status == 200

    def json(self):
        return self._body


class FakeApi:
    """Answers /query like the USGS: time filters, updatedafter, deleted events and the limit."""

    def __init__(self, events, limit=20000):
        self.events = events
        self.limit = limit
        self.fail = False
        self.requests = []

    def __call__(self, url, params, timeout):
        self.requests.append(dict(params))
        if self.fail:
            return Response(503, "Service Unavailable")

        def when(key):
            v = params.get(key)
            return ms(datetime.fromisoformat(v).replace(tzinfo=timezone.utc)) if v else None

        start, end, after = when("starttime"), when("endtime"), when("updatedafter")
        sel = [e for e in self.events
               if (start is None or e["properties"]["time"] >= start)
               and (end is None or e["properties"]["time"] <= end)
               and (after is None or e["properties"]["updated"] > after)
               and (params.get("includedeleted") == "true" or e["properties"]["status"] != "deleted")]
        if len(sel) > self.limit:
            return Response(400, f"{len(sel)} matching events exceeds search limit of {self.limit}.")
        return Response(200, {"metadata": {"count": len(sel)}, "features": copy.deepcopy(sel)})


def fetch_with(api):
    return lambda params: query_api(params, get=api)


def test_flatten_depth_and_time():
    no_id = event("x", 1)
    no_id["id"] = ""
    df = flatten([event("ak1", 1), no_id])
    assert list(df["id"]) == ["ak1"]
    assert df.loc[0, "depth_km"] == 12.5
    assert df.loc[0, "time"] == pd.Timestamp(T0 + timedelta(hours=1))
    assert str(df["time"].dt.tz) == "UTC"


def test_course_sig_class():
    assert list(sig_class(pd.Series([0, 99, 100, 499, 500]))) == ["Low", "Low", "Moderate", "Moderate", "High"]


def test_course_duplicates_on_every_run(tmp_path):
    api = FakeApi([event("ak1", 1), event("ak2", 2)])
    for _ in range(3):
        run_course(tmp_path, "2026-11-30", "2026-12-02", get=api)
    assert len(read_table(tmp_path, "dsa_terremotos_silver")) == 6
    gold = read_table(tmp_path, "dsa_terremotos_gold")
    assert gold["id"].value_counts().to_dict() == {"ak1": 3, "ak2": 3}


def test_course_moves_on_when_the_api_fails(tmp_path, capsys):
    api = FakeApi([event("ak1", 1)])
    run_course(tmp_path, "2026-11-30", "2026-12-02", get=api)
    api.fail = True
    assert run_course(tmp_path, "2026-11-30", "2026-12-02", get=api) == 503
    # the course notebook's message, kept verbatim
    assert "Falha" in capsys.readouterr().out
    # the old file is read again and appended
    assert len(read_table(tmp_path, "dsa_terremotos_silver")) == 2


def test_run_is_idempotent(tmp_path):
    api = FakeApi([event("ak1", 1), event("ak2", 2)])
    now = T0 + timedelta(hours=3)
    run(tmp_path, now, T0, fetch_with(api))
    run(tmp_path, now + timedelta(minutes=15), T0, fetch_with(api))
    assert len(read_table(tmp_path, "terremotos_silver")) == 2
    assert len(read_table(tmp_path, "terremotos_gold")) == 2
    assert len(list((tmp_path / "Files" / "bronze").rglob("*.json"))) == 2


def test_revision_replaces_the_version(tmp_path):
    api = FakeApi([event("ak1", 1, mag=2.0)])
    run(tmp_path, T0 + timedelta(hours=2), T0, fetch_with(api))
    api.events = [event("ak1", 1, mag=3.1, updated=T0 + timedelta(hours=20))]
    run(tmp_path, T0 + timedelta(hours=21), T0, fetch_with(api))
    s = read_table(tmp_path, "terremotos_silver")
    assert len(s) == 1 and s.loc[0, "mag"] == 3.1


def test_old_version_does_not_overwrite(tmp_path):
    new = event("ak1", 1, mag=3.1, updated=T0 + timedelta(hours=20))
    api = FakeApi([new])
    run(tmp_path, T0 + timedelta(hours=21), T0, fetch_with(api))
    from medallion import merge_silver
    r = merge_silver(tmp_path, flatten([event("ak1", 1, mag=2.0)]))
    assert r["updated"] == 0
    assert read_table(tmp_path, "terremotos_silver").loc[0, "mag"] == 3.1


def test_deleted_leaves_the_gold(tmp_path):
    api = FakeApi([event("ak1", 1), event("ak2", 2)])
    run(tmp_path, T0 + timedelta(hours=3), T0, fetch_with(api))
    api.events[1] = event("ak2", 2, status="deleted", updated=T0 + timedelta(hours=30))
    run(tmp_path, T0 + timedelta(hours=31), T0, fetch_with(api))
    assert list(read_table(tmp_path, "terremotos_gold")["id"]) == ["ak1"]
    assert "deleted" in set(read_table(tmp_path, "terremotos_silver")["status"])


def test_incremental_catches_revision_of_old_event(tmp_path):
    api = FakeApi([event("ak1", 1)])
    run(tmp_path, T0 + timedelta(hours=2), T0, fetch_with(api))
    # 90 days later the event is revised; a window of recent dates would never see it again
    later = T0 + timedelta(days=90)
    api.events = [event("ak1", 1, mag=2.6, updated=later)]
    run(tmp_path, later + timedelta(hours=1), fetch=fetch_with(api))
    assert read_table(tmp_path, "terremotos_gold").loc[0, "mag"] == 2.6
    assert api.requests[-1]["starttime"] == "1900-01-01"


def test_watermark_steps_back_by_the_margin(tmp_path):
    assert incremental_request(None, T0, T0 - timedelta(days=1))["starttime"] == "2026-11-30T00:00:00"
    api = FakeApi([event("ak1", 1)])
    run(tmp_path, T0 + timedelta(hours=2), T0, fetch_with(api))
    m = watermark(tmp_path)
    assert incremental_request(m, T0 + timedelta(hours=3), None)["updatedafter"] == "2026-12-01T00:05:00"


def test_preferred_id_that_changes(tmp_path):
    api = FakeApi([event("ak1", 1)])
    run(tmp_path, T0 + timedelta(hours=2), T0, fetch_with(api))
    # the us network takes over the event and ak1 becomes an alias; the old version stays in the silver
    api.events = [event("us9", 1, mag=2.3, ids=",us9,ak1,", updated=T0 + timedelta(hours=5))]
    run(tmp_path, T0 + timedelta(hours=6), T0, fetch_with(api))
    assert len(read_table(tmp_path, "terremotos_silver")) == 2
    assert list(read_table(tmp_path, "terremotos_gold")["id"]) == ["us9"]


def test_id_that_loses_its_origin_becomes_deleted(tmp_path):
    api = FakeApi([event("ak1", 1)])
    run(tmp_path, T0 + timedelta(hours=2), T0, fetch_with(api))
    # as it comes from the USGS: no time, no status, at (0, 0), and listed by the surviving event
    leftover = event("ak1", 1, updated=T0 + timedelta(hours=9), ids=",av7,ak1,")
    leftover["properties"].update(time=None, status=None, mag=None)
    leftover["geometry"]["coordinates"] = [0, 0, None]
    survivor = event("av7", 1, mag=2.2, ids=",av7,ak1,", updated=T0 + timedelta(hours=8))
    api.events = [leftover, survivor]
    api.events[0]["properties"]["time"] = None
    run(tmp_path, T0 + timedelta(hours=10), T0, fetch=lambda p: {"features": copy.deepcopy(api.events)})
    assert list(read_table(tmp_path, "terremotos_gold")["id"]) == ["av7"]


def test_alias_when_the_old_version_already_lists_the_new():
    s = pd.DataFrame({"id": ["ak1", "us9"], "ids": [",ak1,us9,", ",us9,ak1,"], "status": ["reviewed"] * 2,
                      "updated": pd.to_datetime([1, 2], unit="h", utc=True)})
    assert aliases(s) == ["ak1"]


def test_api_failure_writes_nothing(tmp_path):
    api = FakeApi([event("ak1", 1)])
    run(tmp_path, T0 + timedelta(hours=2), T0, fetch_with(api))
    api.fail = True
    with pytest.raises(ApiError):
        run(tmp_path, T0 + timedelta(hours=3), T0, fetch_with(api))
    assert len(list((tmp_path / "Files" / "bronze").rglob("*.json"))) == 1
    assert len(read_table(tmp_path, "terremotos_silver")) == 1


def test_window_over_the_limit_is_split():
    events = [event(f"ak{i}", i * 0.5) for i in range(40)]
    api = FakeApi(events, limit=7)
    r = query_api({"starttime": "2026-12-01T00:00:00", "endtime": "2026-12-02T00:00:00"}, get=api)
    assert sorted(f["id"] for f in r["features"]) == sorted(e["id"] for e in events)
    assert r["metadata"]["count"] == 40
    assert len(api.requests) > 1


def test_delta_history_one_version_per_run(tmp_path):
    from deltalake import DeltaTable
    api = FakeApi([event("ak1", 1, mag=2.0)])
    run(tmp_path, T0 + timedelta(hours=2), T0, fetch_with(api))
    api.events = [event("ak1", 1, mag=3.0, updated=T0 + timedelta(hours=3))]
    run(tmp_path, T0 + timedelta(hours=4), T0, fetch_with(api))
    dt = DeltaTable(str(tmp_path / "Tables" / "terremotos_silver"))
    assert dt.version() == 1
    assert read_table(tmp_path, "terremotos_silver", version=0).loc[0, "mag"] == 2.0


def test_fabric_pipeline_definition():
    p = json.loads((HERE / "fabric" / "pipeline.json").read_text(encoding="utf-8"))
    activities = {a["name"]: a for a in p["properties"]["activities"]}
    assert set(activities) == {"bronze", "silver", "gold"}
    assert activities["silver"]["dependsOn"] == [{"activity": "bronze", "dependencyConditions": ["Succeeded"]}]
    assert activities["gold"]["dependsOn"] == [{"activity": "silver", "dependencyConditions": ["Succeeded"]}]
    assert all(a["type"] == "TridentNotebook" for a in activities.values())
    # every parameter passed to a notebook exists in the pipeline
    params = set(p["properties"].get("parameters", {}))
    for a in activities.values():
        for v in a["typeProperties"].get("parameters", {}).values():
            text = json.dumps(v)
            for name in params:
                text = text.replace(f"pipeline().parameters.{name}", "")
            assert "pipeline().parameters." not in text


def test_fabric_notebooks_compile():
    for f in sorted((HERE / "fabric").glob("*.py")):
        compile(f.read_text(encoding="utf-8"), str(f), "exec")


def cell_with(file, snippet):
    """Code of the Fabric notebook cell that contains the snippet."""
    text = (HERE / "fabric" / file).read_text(encoding="utf-8")
    cells = [c.split("\n", 1)[1] for c in text.split("# CELL ********************")[1:]]
    return next(c.split("# METADATA ****")[0] for c in cells if snippet in c)


def test_spark_flattens_like_pandas(tmp_path):
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    ns = {}
    exec(cell_with("02_silver.py", "def flatten_spark"), ns)
    flatten_spark = ns["flatten_spark"]
    spark = SparkSession.builder.master("local[1]").config("spark.sql.session.timeZone", "UTC").getOrCreate()
    feats = [event("ak1", 1, mag=2.1), event("us2", 2, mag=4.4)]
    path = tmp_path / "bronze.json"
    path.write_text(json.dumps({"features": feats}), encoding="utf-8")
    sp = flatten_spark(spark.read.option("multiline", "true").json(str(path))).toPandas()
    pd_ = flatten(feats)
    assert list(sp["id"]) == list(pd_["id"])
    assert list(sp["depth_km"]) == list(pd_["depth_km"])
    assert list(sp["mag"]) == list(pd_["mag"])
    assert [t.isoformat() for t in pd.to_datetime(sp["time"], utc=True)] == [t.isoformat() for t in pd_["time"]]
