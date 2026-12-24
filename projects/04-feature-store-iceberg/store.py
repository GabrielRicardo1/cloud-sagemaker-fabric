"""Local feature store with the rules of SageMaker Feature Store.

Online store: one record per id, the one with the latest event_time (SQLite).
Offline store: the full history in an Apache Iceberg table (pyiceberg), with the
columns SageMaker appends (write_time, api_invocation_time, is_deleted).
"""
import json
import re
import sqlite3
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
from pyiceberg.catalog.sql import SqlCatalog

# rules of the CreateFeatureGroup API (botocore)
NAME = re.compile(r"[a-zA-Z0-9]([-_]*[a-zA-Z0-9]){0,63}")
RESERVED = {"is_deleted", "write_time", "api_invocation_time"}
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{3})?Z")

ARROW_TYPE = {"Integral": pa.int64(), "Fractional": pa.float64(), "String": pa.string()}
UTC = pa.timestamp("us", tz="UTC")

warnings.filterwarnings("ignore", module="pyiceberg")


def feature_type(series):
    """Same mapping as the SDK's load_feature_definitions: integer, fractional or string."""
    if pd.api.types.is_bool_dtype(series):
        raise TypeError(f"{series.name}: boolean is not a feature type, convert it to 0/1")
    if pd.api.types.is_integer_dtype(series):
        return "Integral"
    if pd.api.types.is_float_dtype(series):
        return "Fractional"
    if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
        return "String"
    raise TypeError(f"{series.name}: dtype {series.dtype} has no matching feature type")


def feature_definitions(df):
    defs = []
    for col in df.columns:
        if not NAME.fullmatch(col) or len(col) > 64:
            raise ValueError(f"invalid feature name: {col}")
        if col in RESERVED:
            raise ValueError(f"{col} is reserved by the offline store")
        defs.append({"FeatureName": col, "FeatureType": feature_type(df[col])})
    return defs


def prepare(df):
    """What the course does with convert_dtypes, made explicit: booleans become 0/1, ids and time become strings."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype("int64")
        elif col.startswith("id_") or col == "event_time":
            df[col] = df[col].astype(str)
    return df


def to_seconds(t):
    if not TIMESTAMP.fullmatch(t):
        raise ValueError(f"event_time is not in the accepted ISO-8601 format: {t}")
    return datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()


class Store:
    def __init__(self, folder=None):
        self.folder = Path(folder or tempfile.mkdtemp(prefix="store_")).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        base = self.folder.as_posix()
        # path without file:/// because pyarrow does not understand /C:/ on Windows
        self.catalog = SqlCatalog("store", uri=f"sqlite:///{base}/catalog.db", warehouse=base)
        if ("offline",) not in self.catalog.list_namespaces():
            self.catalog.create_namespace("offline")
        self.online = sqlite3.connect(self.folder / "online.db")
        self.online.execute(
            "create table if not exists groups (name text primary key, id text, time_col text, defs text, tbl text)"
        )

    # groups

    def create_group(self, name, df, id_, time_col="event_time"):
        if not NAME.fullmatch(name) or len(name) > 64:
            raise ValueError(f"invalid group name: {name}")
        defs = feature_definitions(df)
        types = {d["FeatureName"]: d["FeatureType"] for d in defs}
        if id_ not in types or time_col not in types:
            raise ValueError("id and event_time must be among the features")
        if types[time_col] not in ("String", "Fractional"):
            raise ValueError("event_time must be an ISO-8601 string or Unix seconds")
        schema = pa.schema(
            [(d["FeatureName"], ARROW_TYPE[d["FeatureType"]]) for d in defs]
            + [("write_time", UTC), ("api_invocation_time", UTC), ("is_deleted", pa.bool_())]
        )
        table = "offline." + name.replace("-", "_").lower()
        self.catalog.create_table(table, schema=schema)
        self.online.execute(f'create table "{name}" (id text primary key, ts real, record text)')
        self.online.execute(
            "insert into groups values (?, ?, ?, ?, ?)", (name, id_, time_col, json.dumps(defs), table)
        )
        self.online.commit()
        return defs

    def _group(self, name):
        row = self.online.execute("select id, time_col, defs, tbl from groups where name = ?", (name,)).fetchone()
        if row is None:
            raise KeyError(f"group {name} does not exist")
        return {"id": row[0], "time_col": row[1], "defs": json.loads(row[2]), "table": row[3]}

    def list_groups(self, prefix=""):
        return [n for (n,) in self.online.execute("select name from groups order by name") if n.startswith(prefix)]

    def delete_group(self, name):
        """Like DeleteFeatureGroup: the online store goes away, the offline table stays."""
        self._group(name)
        self.online.execute(f'drop table "{name}"')
        self.online.execute("delete from groups where name = ?", (name,))
        self.online.commit()

    def table(self, name):
        return self.catalog.load_table(self._group(name)["table"])

    def table_by_name(self, table):
        return self.catalog.load_table(table)

    # ingestion and reads

    def ingest(self, name, df, now=None, target=("online", "offline")):
        """Batch PutRecord. The online store only takes a record whose event_time is later than the
        stored one; the rest is history and goes only to the offline store."""
        g = self._group(name)
        cols = [d["FeatureName"] for d in g["defs"]]
        if list(df.columns) != cols:
            raise ValueError("columns differ from the group's feature definitions")
        times = [to_seconds(t) if isinstance(t, str) else float(t) for t in df[g["time_col"]]]
        if "online" in target:
            records = df.to_dict("records")
            rows = [
                (str(r[g["id"]]), t, json.dumps(r, default=_json)) for r, t in zip(records, times)
            ]
            self.online.executemany(
                f'insert into "{name}" values (?, ?, ?) on conflict(id) do update set '
                f'ts = excluded.ts, record = excluded.record where excluded.ts > "{name}".ts',
                rows,
            )
            self.online.commit()
        if "offline" in target:
            now = now or datetime.now(timezone.utc)
            t = self.table(name)
            extra = pd.DataFrame(
                {"write_time": [now] * len(df), "api_invocation_time": [now] * len(df), "is_deleted": False},
                index=df.index,
            )
            tab = pa.Table.from_pandas(pd.concat([df, extra], axis=1), preserve_index=False)
            t.append(tab.cast(t.schema().as_arrow()))

    def get_record(self, name, id_value):
        """GetRecord: only the latest one, or None."""
        row = self.online.execute(f'select record from "{name}" where id = ?', (str(id_value),)).fetchone()
        return json.loads(row[0]) if row else None

    def online_df(self, name):
        return pd.DataFrame([json.loads(r) for (r,) in self.online.execute(f'select record from "{name}"')])

    def offline(self, name, snapshot_id=None):
        scan = self.table(name).scan(snapshot_id=snapshot_id) if snapshot_id else self.table(name).scan()
        return scan.to_pandas()


def compact(table):
    """Rewrites the table as a single file (what OPTIMIZE ... BIN_PACK does in Athena).
    It is a new snapshot: the old ones are still there for time travel."""
    table.overwrite(table.scan().to_arrow())
    return table


def expire_snapshots(table):
    """Drops the snapshots older than the current one (Athena's VACUUM does this and deletes the files)."""
    current = table.current_snapshot()
    table.maintenance.expire_snapshots().older_than(
        datetime.fromtimestamp(current.timestamp_ms / 1000, timezone.utc)
    ).commit()
    return table


def disk_usage(table):
    """MB on disk of the table folder, with data and metadata apart."""
    root = Path(table.location())
    total = lambda p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6 if p.exists() else 0.0
    return {"data": total(root / "data"), "metadata": total(root / "metadata")}


def _json(v):
    if hasattr(v, "item"):
        return v.item()
    raise TypeError(type(v))


def point_in_time(events, features, sql):
    """Runs in DuckDB the same query that would go to Athena."""
    con = duckdb.connect()
    con.register("events", events)
    con.register("features", features)
    return con.sql(sql).df()
