"""Cleaning of the raw data. This is the script that runs inside the SageMaker Processing container.

SageMaker downloads the inputs from S3 to /opt/ml/processing/input/<name>, runs the
script and, at the end, uploads whatever is in /opt/ml/processing/output to S3.
Those are the default paths; locally you can pass others:

    python clean_data.py --input data --output output

It only uses pandas and the standard library, and avoids newer syntax, because the AWS
scikit-learn image (1.2-1) ships Python 3.9 and an older pandas.
"""
import argparse
import json
import os

import pandas as pd

# the input folder name matches the job's ProcessingInput "dados" (see processing_job.py)
INPUT_DIR = "/opt/ml/processing/input/dados"
OUTPUT_DIR = "/opt/ml/processing/output"
# column names come from the course's data file
COLUMNS = ["id", "nome", "idade", "salario"]


def clean(df):
    """Returns (clean data, report of what was done)."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("missing columns in the input file: %s" % missing)

    # int() because json cannot write numpy's int64
    nulls = {c: int(n) for c, n in df.isna().sum().items()}
    rep = {"rows_in": len(df), "nulls_in": nulls}

    df = df.drop_duplicates()
    rep["duplicates_removed"] = rep["rows_in"] - len(df)

    # the same id with different values is not an exact duplicate: drop_duplicates misses it
    conflict = df.loc[df["id"].duplicated(keep=False), "id"].unique().tolist()
    rep["conflicting_ids"] = [int(i) for i in conflict]
    if conflict:
        raise ValueError("repeated ids with different values: %s" % conflict[:10])

    # the median is computed after dropping duplicates and goes into the report,
    # so inference can apply the same value to new data
    median = float(df["idade"].median())
    df = df.assign(
        idade_ausente=df["idade"].isna().astype(int),
        nome=df["nome"].fillna("Desconhecido"),
        idade=df["idade"].fillna(median).round().astype(int),
        salario=df["salario"].astype(float),
    )
    df = df.sort_values("id").reset_index(drop=True)

    rep["median_age"] = median
    rep["names_filled"] = rep["nulls_in"]["nome"]
    rep["ages_imputed"] = int(df["idade_ausente"].sum())
    rep["rows_out"] = len(df)
    return df, rep


def validate(df):
    """Checks the output file must pass before it goes to the model."""
    errors = []
    if df.isna().any().any():
        errors.append("nulls remain: %s" % df.columns[df.isna().any()].tolist())
    if df["id"].duplicated().any():
        errors.append("repeated id")
    if not df["idade"].between(0, 120).all():
        errors.append("age outside 0 to 120")
    if (df["salario"] <= 0).any():
        errors.append("salary less than or equal to zero")
    return errors


def main(argv=None):
    p = argparse.ArgumentParser(description="Clean the raw CSV and write the clean file and a report.")
    p.add_argument("--input", default=INPUT_DIR, help="folder with the raw file")
    p.add_argument("--output", default=OUTPUT_DIR, help="folder for cleaned_data.csv and report.json")
    p.add_argument("--file", default="raw_data.csv", help="name of the raw file inside --input")
    args = p.parse_args(argv)

    df = pd.read_csv(os.path.join(args.input, args.file))
    cleaned, rep = clean(df)
    errors = validate(cleaned)
    if errors:
        # failing here makes the job end as Failed instead of uploading a bad file
        raise SystemExit("validation failed: " + "; ".join(errors))

    os.makedirs(args.output, exist_ok=True)
    cleaned.to_csv(os.path.join(args.output, "cleaned_data.csv"), index=False)
    with open(os.path.join(args.output, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    print("%d rows read, %d written to %s" % (rep["rows_in"], rep["rows_out"], args.output))
    return rep


if __name__ == "__main__":
    main()
