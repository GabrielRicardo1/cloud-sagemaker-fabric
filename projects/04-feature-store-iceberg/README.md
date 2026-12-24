# Project 4: feature store with an offline store in Apache Iceberg

**English** · [Português](README.pt-BR.md)

In the course, three tables generated with Faker (10 thousand customers, 17,001 products and 100 thousand orders) become three SageMaker Feature Store groups, with the online store enabled and the offline store in Apache Iceberg. The notebook ingests the records, reads one customer from the online store, lists the groups and deletes everything.

I do not use an AWS account, so I built a local feature store with the rules the API documentation describes: the online store keeps the record with the latest `event_time` for each id (SQLite), and the offline store keeps the full history in a real Iceberg table (`pyiceberg`, with Parquet on disk and the columns `write_time`, `api_invocation_time` and `is_deleted`). The AWS flow is in [`sagemaker_feature_store.py`](sagemaker_feature_store.py), with boto3, **not executed**.

The course stops at ingestion. The reason to have a feature store is the next step, building the training base without using information from the future, and that is what I tested.

![Point-in-time join](figures/point-in-time-join.png)

What I found:

- The order label has no signal at all, and that works as a test. Every column gives an AUC of 0.50 for `novo_pedido`, within what random scores give (0.496 to 0.504). Any AUC above that in the training base is leakage.
- The history feature only looks good when it sees the order itself. I created a `historico` group with a new version of the customer at each order (how many orders they placed and what fraction was `novo_pedido`), 99,911 versions. Read from the online store, the rate gives an AUC of 0.69; in a point-in-time join with `<=`, 0.81; with `<`, 0.50. With `<=`, the order gets the version of the same instant, which has already counted its label.
- Validating with the wrong feature promises a model that does not exist. An XGBoost trained on the first 80% of the orders with the rate read from the online store shows an AUC of 0.69 on the last 20%. With the feature the online store would have at prediction time (only earlier orders), the same model gives 0.50.
- Writing a little at a time makes the Iceberg table slow and heavy. The documentation says `PutRecord` reaches the offline store in batches of up to 15 minutes, each one a commit on the table. Writing the same 99,911 versions in 300 batches instead of 1, reading the whole table goes from 0.05 s to 2.8 s, and the metadata reaches 38 MB for 1.5 MB of data.
- Compaction fixes the reads, not the disk. Rewritten as a single file, the table is read in 0.03 s again, but the old snapshots are still there (they are what makes time travel work). To free space you have to expire the snapshots and delete the orphan files, and time travel to before the cutoff is gone.
- The course's delete cell deletes every group in the account. It lists the groups without a filter and deletes whatever comes back, from any project, and only the first page of the listing. The cloud script lists with pagination, filters by prefix and deletes only the groups of its own run.
- Deleting the group does not delete the data. According to the `DeleteFeatureGroup` documentation, what went to the offline store stays in S3 and the table stays in Glue. The script has an option to clean up both.
- 131 customers have no age band marked. With the bands in 0/1 columns, an unknown age becomes "no band" without warning.
- The `event_time` in the data is the time the script generated each row. The 100 thousand orders fall within 6.4 seconds. In a feature store, this field decides what is the latest and what is history.
- The cost is a few cents. The course's 127 thousand records mean 127 thousand write units, US$ 0.16 to US$ 1.25 per million (Price List API, the same source as [project 1](../01-architecture-budget)).

![One customer, order by order](figures/one-customer.png)

![Small files](figures/small-files.png)

## How the local feature store works

```mermaid
flowchart LR
    df[DataFrame] -->|ingest| r{event_time later<br>than the stored one?}
    r -->|yes| on[(online store<br>SQLite, 1 row per id)]
    r -->|always| off[(offline store<br>Iceberg table, full history)]
    on -->|get record| p[prediction]
    off -->|point-in-time join<br>DuckDB| t[training base]
```

The online rule is the one from `PutRecord`: the new record only replaces the stored one if its `event_time` is later; otherwise it is history and goes only to the offline store. The point-in-time join is a SQL query (`point_in_time_sql`) that runs in local DuckDB and is the same one the cloud script sends to Athena. It compares `event_time` as text, which works because all of them are in ISO format with milliseconds.

## Files

| file | contents |
|---|---|
| [feature-store-iceberg.ipynb](feature-store-iceberg.ipynb) | the project: data, the course flow, online vs. offline, point-in-time join, small files and compaction, cost |
| [store.py](store.py) | the local feature store: feature definitions with the API rules, online store, offline store in Iceberg, compaction and snapshot expiration |
| [analysis.py](analysis.py) | loading and checking the data, history group, AUC and the validation vs. production test |
| [sagemaker_feature_store.py](sagemaker_feature_store.py) | the same flow on AWS with boto3: groups with the offline store in Iceberg, parallel `PutRecord`, training base in Athena and deletion of only the groups of the run. Not executed; the API requests are checked in the tests against the botocore service model |
| [test_feature_store.py](test_feature_store.py) | name and type rules, the `event_time` rule in the online store, deletion that keeps the offline store, `<` and `<=` joins, join equal to pandas `merge_asof`, compaction without losing rows, boto3 requests, pagination and filtering of the deletion |
| `data/` | the three course tables, compressed |

## Limitations

- Nothing ran on AWS. The local store follows the rules written in the API documentation, but it does not reproduce what is not written there, such as durability, the exact replication time to the offline store and the way SageMaker organizes the files in S3.
- Read time was measured on the local disk. On S3 each file is a request, so the cost of many small files tends to be higher, but I did not measure it.
- `pyiceberg` does not compact on its own: compaction here rewrites the whole table, and snapshot expiration does not delete the files. In Athena, `OPTIMIZE ... REWRITE DATA USING BIN_PACK` and `VACUUM` play that role.
- The `historico` group and the correction record for customer C1 are mine, not the course's. The label and the orders are the course's.
