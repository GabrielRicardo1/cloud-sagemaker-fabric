"""Gera o arquivo de dados brutos do projeto: 100 pessoas, com nomes e idades faltando e 5 linhas duplicadas.

Mesma receita do material do curso, com semente fixa para o arquivo sair igual toda vez.

    python gera_dados_brutos.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).parent


def gerar(n=100, duplicatas=5, semente=42):
    rng = np.random.default_rng(semente)
    ids = np.arange(1, n + 1)
    df = pd.DataFrame({
        "id": ids,
        "nome": [None if i % 10 == 0 else f"Nome_{i}" for i in ids],
        "idade": [np.nan if i % 15 == 0 else rng.integers(18, 70) for i in ids],
        "salario": rng.integers(30_000, 100_000, size=n),
    })
    df = pd.concat([df, df.sample(duplicatas, random_state=semente)])
    return df.sample(frac=1, random_state=semente).reset_index(drop=True)


if __name__ == "__main__":
    destino = AQUI / "dados" / "dados_brutos.csv"
    destino.parent.mkdir(exist_ok=True)
    gerar().to_csv(destino, index=False)
    print(f"gravado {destino}")
