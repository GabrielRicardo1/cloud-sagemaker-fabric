"""Generates the project's raw data file: 100 people, with missing names and ages and 5 duplicated rows.

Same recipe as the course material, with a fixed seed so the file comes out the same every time.

    python make_raw_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def generate(n=100, duplicates=5, seed=42):
    rng = np.random.default_rng(seed)
    ids = np.arange(1, n + 1)
    # column names and values follow the course's file
    df = pd.DataFrame({
        "id": ids,
        "nome": [None if i % 10 == 0 else f"Nome_{i}" for i in ids],
        "idade": [np.nan if i % 15 == 0 else rng.integers(18, 70) for i in ids],
        "salario": rng.integers(30_000, 100_000, size=n),
    })
    df = pd.concat([df, df.sample(duplicates, random_state=seed)])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    dest = HERE / "data" / "raw_data.csv"
    dest.parent.mkdir(exist_ok=True)
    generate().to_csv(dest, index=False)
    print(f"wrote {dest}")
