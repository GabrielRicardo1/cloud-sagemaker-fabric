"""Limpeza dos dados brutos. É o script que roda dentro do container do SageMaker Processing.

O SageMaker baixa as entradas do S3 para /opt/ml/processing/input/<nome>, roda o
script e, no fim, sobe o que estiver em /opt/ml/processing/output para o S3.
Os caminhos padrão são esses; localmente dá para passar outros:

    python limpa_dados.py --input dados --output saida

Só usa pandas e a biblioteca padrão, e evita sintaxe nova, porque a imagem de
scikit-learn da AWS (1.2-1) vem com Python 3.9 e um pandas mais antigo.
"""
import argparse
import json
import os

import pandas as pd

ENTRADA = "/opt/ml/processing/input/dados"
SAIDA = "/opt/ml/processing/output"
COLUNAS = ["id", "nome", "idade", "salario"]


def limpar(df):
    """Devolve (dados limpos, relatório do que foi feito)."""
    faltando = [c for c in COLUNAS if c not in df.columns]
    if faltando:
        raise ValueError("colunas ausentes no arquivo de entrada: %s" % faltando)

    # int() porque o json não grava o int64 do numpy
    nulos = {c: int(n) for c, n in df.isna().sum().items()}
    rel = {"linhas_entrada": len(df), "nulos_entrada": nulos}

    df = df.drop_duplicates()
    rel["duplicatas_removidas"] = rel["linhas_entrada"] - len(df)

    # mesmo id com valores diferentes não é duplicata exata: drop_duplicates não pega
    conflito = df.loc[df["id"].duplicated(keep=False), "id"].unique().tolist()
    rel["ids_em_conflito"] = [int(i) for i in conflito]
    if conflito:
        raise ValueError("ids repetidos com valores diferentes: %s" % conflito[:10])

    # a mediana é calculada depois de tirar as duplicatas e vai para o relatório,
    # para a inferência poder aplicar o mesmo valor em dado novo
    mediana = float(df["idade"].median())
    df = df.assign(
        idade_ausente=df["idade"].isna().astype(int),
        nome=df["nome"].fillna("Desconhecido"),
        idade=df["idade"].fillna(mediana).round().astype(int),
        salario=df["salario"].astype(float),
    )
    df = df.sort_values("id").reset_index(drop=True)

    rel["mediana_idade"] = mediana
    rel["nomes_preenchidos"] = rel["nulos_entrada"]["nome"]
    rel["idades_imputadas"] = int(df["idade_ausente"].sum())
    rel["linhas_saida"] = len(df)
    return df, rel


def validar(df):
    """Checagens que o arquivo de saída tem que passar antes de ir para o modelo."""
    erros = []
    if df.isna().any().any():
        erros.append("ainda há nulos: %s" % df.columns[df.isna().any()].tolist())
    if df["id"].duplicated().any():
        erros.append("id repetido")
    if not df["idade"].between(0, 120).all():
        erros.append("idade fora de 0 a 120")
    if (df["salario"] <= 0).any():
        erros.append("salário menor ou igual a zero")
    return erros


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=ENTRADA)
    p.add_argument("--output", default=SAIDA)
    p.add_argument("--arquivo", default="dados_brutos.csv")
    args = p.parse_args(argv)

    df = pd.read_csv(os.path.join(args.input, args.arquivo))
    limpo, rel = limpar(df)
    erros = validar(limpo)
    if erros:
        # falhar aqui faz o job terminar como Failed, em vez de subir um arquivo ruim
        raise SystemExit("validação falhou: " + "; ".join(erros))

    os.makedirs(args.output, exist_ok=True)
    limpo.to_csv(os.path.join(args.output, "dados_limpos.csv"), index=False)
    with open(os.path.join(args.output, "relatorio.json"), "w", encoding="utf-8") as f:
        json.dump(rel, f, ensure_ascii=False, indent=2)

    print("%d linhas lidas, %d gravadas em %s" % (rel["linhas_entrada"], rel["linhas_saida"], args.output))
    return rel


if __name__ == "__main__":
    main()
