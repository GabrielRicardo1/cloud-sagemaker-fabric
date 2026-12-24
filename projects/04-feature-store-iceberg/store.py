"""Feature store local com as regras do SageMaker Feature Store.

Loja online: um registro por id, o de event_time mais recente (SQLite).
Loja offline: todo o histórico numa tabela Apache Iceberg (pyiceberg), com as
colunas que o SageMaker acrescenta (write_time, api_invocation_time, is_deleted).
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

# regras da API CreateFeatureGroup (botocore)
NOME = re.compile(r"[a-zA-Z0-9]([-_]*[a-zA-Z0-9]){0,63}")
RESERVADOS = {"is_deleted", "write_time", "api_invocation_time"}
TEMPO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{3})?Z")

TIPO_ARROW = {"Integral": pa.int64(), "Fractional": pa.float64(), "String": pa.string()}
UTC = pa.timestamp("us", tz="UTC")

warnings.filterwarnings("ignore", module="pyiceberg")


def tipo_feature(serie):
    """Mesma tradução do load_feature_definitions do SDK: inteiro, decimal ou texto."""
    if pd.api.types.is_bool_dtype(serie):
        raise TypeError(f"{serie.name}: booleano não é tipo de feature, converta para 0/1")
    if pd.api.types.is_integer_dtype(serie):
        return "Integral"
    if pd.api.types.is_float_dtype(serie):
        return "Fractional"
    if pd.api.types.is_string_dtype(serie) or pd.api.types.is_object_dtype(serie):
        return "String"
    raise TypeError(f"{serie.name}: tipo {serie.dtype} não tem feature correspondente")


def definicoes(df):
    defs = []
    for col in df.columns:
        if not NOME.fullmatch(col) or len(col) > 64:
            raise ValueError(f"nome de feature inválido: {col}")
        if col in RESERVADOS:
            raise ValueError(f"{col} é reservado pela loja offline")
        defs.append({"FeatureName": col, "FeatureType": tipo_feature(df[col])})
    return defs


def preparar(df):
    """O que o curso faz com convert_dtypes, explícito: booleanos viram 0/1, ids e tempo viram texto."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype("int64")
        elif col.startswith("id_") or col == "event_time":
            df[col] = df[col].astype(str)
    return df


def segundos(t):
    if not TEMPO.fullmatch(t):
        raise ValueError(f"event_time fora do formato ISO-8601 aceito: {t}")
    return datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()


class Loja:
    def __init__(self, pasta=None):
        self.pasta = Path(pasta or tempfile.mkdtemp(prefix="loja_")).resolve()
        self.pasta.mkdir(parents=True, exist_ok=True)
        base = self.pasta.as_posix()
        # caminho sem file:/// porque o pyarrow não entende /C:/ no Windows
        self.catalogo = SqlCatalog("loja", uri=f"sqlite:///{base}/catalogo.db", warehouse=base)
        if ("offline",) not in self.catalogo.list_namespaces():
            self.catalogo.create_namespace("offline")
        self.online = sqlite3.connect(self.pasta / "online.db")
        self.online.execute(
            "create table if not exists grupos (nome text primary key, id text, tempo text, defs text, tabela text)"
        )

    # grupos

    def criar_grupo(self, nome, df, id_, tempo="event_time"):
        if not NOME.fullmatch(nome) or len(nome) > 64:
            raise ValueError(f"nome de grupo inválido: {nome}")
        defs = definicoes(df)
        tipos = {d["FeatureName"]: d["FeatureType"] for d in defs}
        if id_ not in tipos or tempo not in tipos:
            raise ValueError("id e event_time precisam estar entre as features")
        if tipos[tempo] not in ("String", "Fractional"):
            raise ValueError("event_time tem que ser texto ISO-8601 ou segundos Unix")
        schema = pa.schema(
            [(d["FeatureName"], TIPO_ARROW[d["FeatureType"]]) for d in defs]
            + [("write_time", UTC), ("api_invocation_time", UTC), ("is_deleted", pa.bool_())]
        )
        tabela = "offline." + nome.replace("-", "_").lower()
        self.catalogo.create_table(tabela, schema=schema)
        self.online.execute(f'create table "{nome}" (id text primary key, tempo real, registro text)')
        self.online.execute(
            "insert into grupos values (?, ?, ?, ?, ?)", (nome, id_, tempo, json.dumps(defs), tabela)
        )
        self.online.commit()
        return defs

    def _grupo(self, nome):
        lin = self.online.execute("select id, tempo, defs, tabela from grupos where nome = ?", (nome,)).fetchone()
        if lin is None:
            raise KeyError(f"grupo {nome} não existe")
        return {"id": lin[0], "tempo": lin[1], "defs": json.loads(lin[2]), "tabela": lin[3]}

    def listar(self, prefixo=""):
        return [n for (n,) in self.online.execute("select nome from grupos order by nome") if n.startswith(prefixo)]

    def apagar_grupo(self, nome):
        """Como o DeleteFeatureGroup: some a loja online, a tabela offline fica."""
        self._grupo(nome)
        self.online.execute(f'drop table "{nome}"')
        self.online.execute("delete from grupos where nome = ?", (nome,))
        self.online.commit()

    def tabela(self, nome):
        return self.catalogo.load_table(self._grupo(nome)["tabela"])

    def tabela_por_nome(self, tabela):
        return self.catalogo.load_table(tabela)

    # ingestão e leitura

    def ingerir(self, nome, df, agora=None, alvo=("online", "offline")):
        """PutRecord em lote. Na online só entra o registro com event_time maior que o guardado;
        o resto é histórico e vai só para a offline."""
        g = self._grupo(nome)
        cols = [d["FeatureName"] for d in g["defs"]]
        if list(df.columns) != cols:
            raise ValueError("colunas diferentes das definições do grupo")
        tempos = [segundos(t) if isinstance(t, str) else float(t) for t in df[g["tempo"]]]
        if "online" in alvo:
            registros = df.to_dict("records")
            linhas = [
                (str(r[g["id"]]), t, json.dumps(r, default=_json)) for r, t in zip(registros, tempos)
            ]
            self.online.executemany(
                f'insert into "{nome}" values (?, ?, ?) on conflict(id) do update set '
                f'tempo = excluded.tempo, registro = excluded.registro where excluded.tempo > "{nome}".tempo',
                linhas,
            )
            self.online.commit()
        if "offline" in alvo:
            agora = agora or datetime.now(timezone.utc)
            t = self.tabela(nome)
            extra = pd.DataFrame(
                {"write_time": [agora] * len(df), "api_invocation_time": [agora] * len(df), "is_deleted": False},
                index=df.index,
            )
            tab = pa.Table.from_pandas(pd.concat([df, extra], axis=1), preserve_index=False)
            t.append(tab.cast(t.schema().as_arrow()))

    def obter(self, nome, valor_id):
        """GetRecord: só o mais recente, ou None."""
        lin = self.online.execute(f'select registro from "{nome}" where id = ?', (str(valor_id),)).fetchone()
        return json.loads(lin[0]) if lin else None

    def online_df(self, nome):
        return pd.DataFrame([json.loads(r) for (r,) in self.online.execute(f'select registro from "{nome}"')])

    def offline(self, nome, snapshot_id=None):
        scan = self.tabela(nome).scan(snapshot_id=snapshot_id) if snapshot_id else self.tabela(nome).scan()
        return scan.to_pandas()


def compactar(tabela):
    """Reescreve a tabela num arquivo só (o que o OPTIMIZE ... BIN_PACK faz no Athena).
    É um snapshot novo: os antigos continuam lá para a viagem no tempo."""
    tabela.overwrite(tabela.scan().to_arrow())
    return tabela


def expirar(tabela):
    """Esquece os snapshots anteriores ao atual (o VACUUM do Athena faz isso e apaga os arquivos)."""
    atual = tabela.current_snapshot()
    tabela.maintenance.expire_snapshots().older_than(
        datetime.fromtimestamp(atual.timestamp_ms / 1000, timezone.utc)
    ).commit()
    return tabela


def disco(tabela):
    """MB em disco da pasta da tabela, separando dados e metadados."""
    raiz = Path(tabela.location())
    soma = lambda p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6 if p.exists() else 0.0
    return {"dados": soma(raiz / "data"), "metadados": soma(raiz / "metadata")}


def _json(v):
    if hasattr(v, "item"):
        return v.item()
    raise TypeError(type(v))


def ponto_no_tempo(eventos, features, sql):
    """Roda no DuckDB a mesma consulta que iria para o Athena."""
    con = duckdb.connect()
    con.register("eventos", eventos)
    con.register("features", features)
    return con.sql(sql).df()
