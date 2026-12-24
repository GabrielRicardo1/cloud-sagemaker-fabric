"""Bronze, silver and gold pipeline for the USGS earthquakes, local, on Delta Lake.

Two versions side by side:

- `run_course`: what the three course notebooks do, swapping Fabric's Spark
  for pandas and the Lakehouse metastore for Delta tables in a folder.
- `run`: mine, incremental by update time, with an append-only bronze,
  a MERGE into the silver and a recomputed gold.

`root` plays the Lakehouse: `root/Files` for files and `root/Tables` for the
Delta tables, as in OneLake.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import requests
from deltalake import DeltaTable, write_deltalake

URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
API_LIMIT = 20000
# step back from the watermark to catch what the API indexes late; the MERGE makes the overlap harmless
MARGIN = timedelta(hours=1)
COURSE_FILE = "dsa_dados_terremotos.json"

SILVER_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("longitude", pa.float64()),
    ("latitude", pa.float64()),
    ("depth_km", pa.float64()),
    ("title", pa.string()),
    ("place_description", pa.string()),
    ("sig", pa.int64()),
    ("mag", pa.float64()),
    ("magType", pa.string()),
    ("event_type", pa.string()),
    ("status", pa.string()),
    ("net", pa.string()),
    ("ids", pa.string()),
    ("time", pa.timestamp("us", tz="UTC")),
    ("updated", pa.timestamp("us", tz="UTC")),
])


def iso(t):
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def table_path(root, name):
    return Path(root) / "Tables" / name


def read_table(root, name, version=None):
    path = table_path(root, name)
    if not DeltaTable.is_deltatable(str(path)):
        return None
    dt = DeltaTable(str(path))
    if version is not None:
        dt.load_as_version(version)
    return dt.to_pyarrow_table().to_pandas()


# ---------------------------------------------------------------- API

class ApiError(RuntimeError):
    pass


def query_api(params, get=requests.get):
    """GET on /query. If the window goes over the 20 thousand event limit, splits it in half."""
    r = get(URL, params={"format": "geojson", **params}, timeout=300)
    if r.status_code == 400 and "exceeds search limit" in r.text and "endtime" in params:
        start = datetime.fromisoformat(params["starttime"]).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(params["endtime"]).replace(tzinfo=timezone.utc)
        if end - start < timedelta(minutes=2):
            raise ApiError(r.text)
        middle = start + (end - start) / 2
        a = query_api({**params, "endtime": iso(middle)}, get)
        b = query_api({**params, "starttime": iso(middle)}, get)
        # a window's bounds are inclusive on both sides
        seen = {(f["id"], f["properties"]["updated"]) for f in a["features"]}
        extra = [f for f in b["features"] if (f["id"], f["properties"]["updated"]) not in seen]
        return {"metadata": {**b["metadata"], "count": len(a["features"]) + len(extra)},
                "features": a["features"] + extra}
    if r.status_code != 200:
        raise ApiError(f"{r.status_code}: {r.text[:300]}")
    return r.json()


# ---------------------------------------------------------------- flatten

def flatten(features):
    """One row per event with the fields the silver keeps.

    The third coordinate of the USGS GeoJSON is depth in km (positive downward),
    not elevation. Deleted events may come without an id; those are dropped.
    With includedeleted there are also ids that lost their origin in a network
    merge: no time, no status and at (0, 0). They go in as deleted.
    """
    rows = []
    for f in features:
        if not f.get("id"):
            continue
        p = f["properties"]
        c = (f.get("geometry") or {}).get("coordinates") or [None, None, None]
        no_origin = p.get("time") is None
        rows.append({
            "id": f["id"], "longitude": c[0], "latitude": c[1], "depth_km": c[2],
            "title": p.get("title"), "place_description": p.get("place"),
            "sig": p.get("sig"), "mag": p.get("mag"), "magType": p.get("magType"),
            "event_type": p.get("type"), "status": "deleted" if no_origin else p.get("status"),
            "net": p.get("net"),
            "ids": p.get("ids"), "time": p.get("time"), "updated": p.get("updated"),
        })
    df = pd.DataFrame(rows, columns=SILVER_SCHEMA.names)
    for c in ("time", "updated"):
        df[c] = pd.to_datetime(df[c], unit="ms", utc=True).astype("datetime64[us, UTC]")
    df["sig"] = df["sig"].astype("Int64")
    for c in ("longitude", "latitude", "depth_km", "mag"):
        df[c] = df[c].astype("float64")
    return df


def to_arrow(df, schema=SILVER_SCHEMA):
    return pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False)


def sig_class(sig):
    """Bands from the course gold notebook."""
    return np.select([sig < 100, sig < 500], ["Low", "Moderate"], "High")


# ---------------------------------------------------------------- course

def run_course(root, start, end, get=requests.get):
    """The three course notebooks, in the order of the Data Factory pipeline.

    Bronze: overwrites a single file; if the API fails, prints and moves on.
    Silver: reads that file and appends to the table (mode append).
    Gold: reads the silver with time > start, classifies and overwrites.
    """
    root = Path(root)
    files = root / "Files"
    files.mkdir(parents=True, exist_ok=True)

    r = get(URL, params={"format": "geojson", "starttime": start, "endtime": end}, timeout=300)
    if r.status_code == 200:
        (files / COURSE_FILE).write_text(json.dumps(r.json()["features"]), encoding="utf-8")
    else:
        # the course notebook's own message, kept verbatim
        print("Falha ao buscar dados. Código de status:", r.status_code)

    features = json.loads((files / COURSE_FILE).read_text(encoding="utf-8"))
    df = pd.DataFrame({
        "id": [f["id"] for f in features],
        "longitude": [f["geometry"]["coordinates"][0] for f in features],
        "latitude": [f["geometry"]["coordinates"][1] for f in features],
        "elevation": [f["geometry"]["coordinates"][2] for f in features],
        "title": [f["properties"]["title"] for f in features],
        "place_description": [f["properties"]["place"] for f in features],
        "sig": [f["properties"]["sig"] for f in features],
        "mag": [f["properties"]["mag"] for f in features],
        "magType": [f["properties"]["magType"] for f in features],
        "time": [f["properties"]["time"] for f in features],
        "updated": [f["properties"]["updated"] for f in features],
    })
    for c in ("time", "updated"):
        df[c] = pd.to_datetime(df[c], unit="ms", utc=True).astype("datetime64[us, UTC]")
    for c in ("longitude", "latitude", "elevation", "mag"):
        df[c] = df[c].astype("float64")
    write_deltalake(table_path(root, "dsa_terremotos_silver"), df, mode="append")

    silver = read_table(root, "dsa_terremotos_silver")
    cutoff = pd.Timestamp(start, tz="UTC")
    gold = silver[silver["time"] > cutoff].copy()
    gold["sig_class"] = sig_class(gold["sig"])
    write_deltalake(table_path(root, "dsa_terremotos_gold"), gold, mode="overwrite", schema_mode="overwrite")
    return r.status_code


# ---------------------------------------------------------------- my version

def watermark(root):
    """Largest `updated` already written to the silver, or None on the first run."""
    silver = read_table(root, "terremotos_silver")
    if silver is None or silver.empty:
        return None
    return silver["updated"].max().to_pydatetime()


def incremental_request(mark, now, load_start):
    """Parameters of the next query.

    On the first run, load the requested window. After that, everything that
    changed since the watermark, from any origin date (old starttime; the API
    default would be only the last 30 days), including deleted events.
    """
    if mark is None:
        return {"starttime": iso(load_start), "endtime": iso(now), "includedeleted": "true"}
    return {"updatedafter": iso(mark - MARGIN), "starttime": "1900-01-01",
            "endtime": iso(now), "includedeleted": "true"}


def write_bronze(root, response, now, params):
    """Each run becomes a new file; nothing is overwritten."""
    folder = Path(root) / "Files" / "bronze" / "terremotos" / f"dia={now:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"rodada_{now:%Y%m%dT%H%M%S}.json"
    path.write_text(json.dumps({"pedido": params, **response}), encoding="utf-8")
    return path


def merge_silver(root, df):
    """MERGE on id: inserts the new, replaces only if the incoming version is more recent."""
    path = table_path(root, "terremotos_silver")
    # the same response can carry an event twice (split windows); keep the latest version
    df = df.sort_values("updated").drop_duplicates("id", keep="last")
    source = to_arrow(df)
    if not DeltaTable.is_deltatable(str(path)):
        write_deltalake(path, source, mode="overwrite")
        return {"inserted": len(df), "updated": 0}
    m = (DeltaTable(str(path))
         .merge(source, "t.id = s.id", source_alias="s", target_alias="t")
         .when_matched_update_all(predicate="s.updated > t.updated")
         .when_not_matched_insert_all()
         .execute())
    return {"inserted": m["num_target_rows_inserted"], "updated": m["num_target_rows_updated"]}


def aliases(silver):
    """ids that became an alias of another event.

    When two networks record the same quake, the USGS merges both origins and
    one of the ids becomes the preferred one; the event's `ids` field lists all
    of them. An old id stored in the silver that shows up in another event's
    `ids` is the same quake. The old version may list the new id too, so only
    events updated later count. The same rule is in the Fabric gold notebook.
    """
    s = silver[["id", "ids", "updated", "status"]]
    owners = s[s["status"] != "deleted"].assign(
        alias=lambda d: d["ids"].fillna("").str.strip(",").str.split(",")).explode("alias")
    owners = owners[(owners["alias"] != "") & (owners["alias"] != owners["id"])]
    j = owners.merge(s, left_on="alias", right_on="id", suffixes=("_owner", ""))
    return sorted(j.loc[j["updated_owner"] > j["updated"], "id"].unique())


def build_gold(root):
    """Gold recomputed from the silver: no deleted events, no aliases, with the course class."""
    silver = read_table(root, "terremotos_silver")
    out = set(aliases(silver))
    gold = silver[(silver["status"] != "deleted") & ~silver["id"].isin(out)].copy()
    gold["sig_class"] = sig_class(gold["sig"].astype("float64"))
    gold = gold.drop(columns=["ids"]).sort_values("time").reset_index(drop=True)
    write_deltalake(table_path(root, "terremotos_gold"), gold, mode="overwrite", schema_mode="overwrite")
    return gold


def run(root, now, load_start=None, fetch=query_api):
    """One pipeline run. If the API fails, the exception propagates and nothing is written."""
    mark = watermark(root)
    params = incremental_request(mark, now, load_start or now - timedelta(days=1))
    response = fetch(params)
    bronze = write_bronze(root, response, now, params)
    counts = merge_silver(root, flatten(response["features"]))
    gold = build_gold(root)
    return {"bronze": bronze.name, "received": len(response["features"]), **counts, "gold": len(gold)}
