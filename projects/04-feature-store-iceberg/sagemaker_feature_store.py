"""Versão do projeto 4 para a AWS, só com boto3. Não foi executada: não tenho conta.

Cria os grupos com a loja offline em Iceberg, ingere com PutRecord, lê da online,
monta a base de treino no Athena com a mesma consulta que roda no DuckDB local e
apaga só os grupos desta execução.

    python sagemaker_feature_store.py --bucket meu-bucket --role arn:aws:iam::123:role/sm
"""
import argparse
import io
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import boto3
import pandas as pd

from analise import carregar, historico_clientes
from loja import definicoes

PREFIXO = "fsdsa-"
GRUPOS = {"clientes": "id_cliente", "produtos": "id_produto", "pedidos": "id_pedido", "historico": "id_cliente"}


def pedido_criacao(nome, df, id_, bucket, prefixo_s3, role, formato="Iceberg"):
    return {
        "FeatureGroupName": nome,
        "RecordIdentifierFeatureName": id_,
        "EventTimeFeatureName": "event_time",
        "FeatureDefinitions": definicoes(df),
        "OnlineStoreConfig": {"EnableOnlineStore": True},
        "OfflineStoreConfig": {"S3StorageConfig": {"S3Uri": f"s3://{bucket}/{prefixo_s3}"}, "TableFormat": formato},
        "RoleArn": role,
    }


def esperar(sm, nome, intervalo=5, limite=900):
    inicio = time.time()
    while True:
        status = sm.describe_feature_group(FeatureGroupName=nome)["FeatureGroupStatus"]
        if status != "Creating":
            break
        if time.time() - inicio > limite:
            raise TimeoutError(nome)
        time.sleep(intervalo)
    if status != "Created":
        raise RuntimeError(f"{nome} terminou como {status}")


def registro(linha):
    """PutRecord recebe tudo como texto; valor nulo fica de fora do registro."""
    rec = []
    for k, v in linha.items():
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        rec.append({"FeatureName": k, "ValueAsString": str(v)})
    return rec


def ingerir(rt, nome, df, threads=16):
    def put(linha):
        rt.put_record(FeatureGroupName=nome, Record=registro(linha))

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(put, df.to_dict("records")))


def grupos_da_execucao(sm, prefixo):
    """Lista paginada e filtrada pelo prefixo. O curso apaga tudo o que a primeira
    página de list_feature_groups devolve, de qualquer projeto da conta."""
    nomes = []
    for pagina in sm.get_paginator("list_feature_groups").paginate(NameContains=prefixo):
        nomes += [g["FeatureGroupName"] for g in pagina["FeatureGroupSummaries"]
                  if g["FeatureGroupName"].startswith(prefixo)]
    return nomes


def apagar(sm, s3, glue, nomes, limpar_offline=False):
    """DeleteFeatureGroup não apaga o que foi para o S3 nem a tabela no Glue."""
    for nome in nomes:
        desc = sm.describe_feature_group(FeatureGroupName=nome)
        sm.delete_feature_group(FeatureGroupName=nome)
        if not limpar_offline:
            continue
        off = desc["OfflineStoreConfig"]
        uri = off["S3StorageConfig"]["ResolvedOutputS3Uri"]
        bucket, _, chave = uri.removeprefix("s3://").partition("/")
        for pagina in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=chave):
            objs = [{"Key": o["Key"]} for o in pagina.get("Contents", [])]
            if objs:
                s3.delete_objects(Bucket=bucket, Delete={"Objects": objs})
        cat = off["DataCatalogConfig"]
        glue.delete_table(DatabaseName=cat["Database"], Name=cat["TableName"])


def sql_ponto_no_tempo(eventos, features, id_, chave, colunas_evento, colunas_feature, inclusive=False):
    """Para cada evento, a versão mais recente da feature anterior a ele.
    Com inclusive=True entra também a versão do mesmo instante, que já pode conter o próprio evento.
    O event_time é texto ISO com milissegundos; nesse formato comparar texto é comparar tempo.
    A marca de registro apagado (is_deleted) tem features nulas, então apagar também vale aqui."""
    op = "<=" if inclusive else "<"
    ce = ", ".join(f'e."{c}"' for c in colunas_evento)
    cf = ", ".join(f'f."{c}"' for c in colunas_feature)
    saida = ", ".join(f'"{c}"' for c in colunas_evento + colunas_feature)
    return f"""
with candidatos as (
    select {ce}, {cf},
           row_number() over (
               partition by e."{chave}"
               order by f."event_time" desc, f."write_time" desc, f."api_invocation_time" desc
           ) as ordem
    from {eventos} e
    left join {features} f
      on f."{id_}" = e."{id_}" and f."event_time" {op} e."event_time"
)
select {saida} from candidatos where ordem = 1
"""


def consultar(athena, s3, sql, banco, saida, intervalo=2):
    qid = athena.start_query_execution(
        QueryString=sql, QueryExecutionContext={"Database": banco}, ResultConfiguration={"OutputLocation": saida}
    )["QueryExecutionId"]
    while True:
        st = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
        if st["State"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(intervalo)
    if st["State"] != "SUCCEEDED":
        raise RuntimeError(st.get("StateChangeReason", st["State"]))
    bucket, _, chave = saida.removeprefix("s3://").partition("/")
    corpo = s3.get_object(Bucket=bucket, Key=f"{chave.rstrip('/')}/{qid}.csv")["Body"].read()
    return pd.read_csv(io.BytesIO(corpo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--role", required=True)
    ap.add_argument("--regiao", default="us-east-1")
    ap.add_argument("--prefixo-s3", default="feature-store-p4")
    ap.add_argument("--limpar-offline", action="store_true")
    a = ap.parse_args()

    sessao = boto3.Session(region_name=a.regiao)
    sm, rt = sessao.client("sagemaker"), sessao.client("sagemaker-featurestore-runtime")
    s3, glue, athena = sessao.client("s3"), sessao.client("glue"), sessao.client("athena")

    d = carregar()
    d["historico"] = historico_clientes(d["pedidos"])
    marca = datetime.now(timezone.utc).strftime("%m-%d-%H-%M")
    nomes = {k: f"{PREFIXO}{k}-{marca}" for k in GRUPOS}

    try:
        for k, id_ in GRUPOS.items():
            sm.create_feature_group(**pedido_criacao(nomes[k], d[k], id_, a.bucket, a.prefixo_s3, a.role))
        for nome in nomes.values():
            esperar(sm, nome)
        for k in GRUPOS:
            ingerir(rt, nomes[k], d[k])

        print(rt.get_record(FeatureGroupName=nomes["clientes"], RecordIdentifierValueAsString="C1")["Record"])

        # a réplica para a loja offline leva alguns minutos
        cat = {k: sm.describe_feature_group(FeatureGroupName=n)["OfflineStoreConfig"]["DataCatalogConfig"]
               for k, n in nomes.items()}
        saida = f"s3://{a.bucket}/{a.prefixo_s3}/athena/"
        alvo = len(d["historico"])
        while True:
            n = consultar(athena, s3, f'select count(*) as n from "{cat["historico"]["TableName"]}"',
                          cat["historico"]["Database"], saida).n[0]
            if n >= alvo:
                break
            time.sleep(60)

        sql = sql_ponto_no_tempo(
            f'"{cat["pedidos"]["TableName"]}"', f'"{cat["historico"]["TableName"]}"', "id_cliente", "id_pedido",
            ["id_pedido", "id_cliente", "id_produto", "event_time", "novo_pedido"],
            ["pedidos_ate_agora", "taxa_novo"],
        )
        base = consultar(athena, s3, sql, cat["pedidos"]["Database"], saida)
        print(base.shape)
    finally:
        # só os desta execução, e só os que chegaram a ser criados
        criados = [n for n in grupos_da_execucao(sm, PREFIXO) if n in nomes.values()]
        apagar(sm, s3, glue, criados, a.limpar_offline)


if __name__ == "__main__":
    main()
