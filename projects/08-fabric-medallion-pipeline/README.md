# Project 8: bronze, silver and gold pipeline in Microsoft Fabric

**English** · [Português](README.pt-BR.md)

The course builds a lakehouse in Fabric with three notebooks in sequence over the earthquakes from the USGS API: the bronze downloads July 17 and 18, 2025 and writes a JSON file, the silver flattens it and appends it to a Delta table, and the gold classifies by significance. A Data Factory pipeline runs the three on a schedule, and the rest of the chapter is the SQL analytics endpoint and a report on top of the gold.

I don't have a Fabric account (the trial requires an organizational account, and my work account is not an option for this), so I ran it locally: the lakehouse is a folder with `Files/` and `Tables/`, the tables are real Delta tables written by `deltalake` (delta-rs), and the SQL endpoint is DuckDB reading those tables. The PySpark notebooks, the Data Factory pipeline and the T-SQL queries are in [`fabric/`](fabric), **written but not executed**.

What I wanted to know is whether the pipeline stays correct once it is scheduled, which is the point of the Data Factory lesson. To avoid depending on a simulation, [`record_runs.py`](record_runs.py) queried the real API every 15 minutes for two hours on 12/23/2026, and the notebook feeds those responses through both pipelines.

![24 h window every 15 minutes](figures/scheduling.png)

- Scheduled as is, the course pipeline repeats everything. The silver writes with `mode('append')` and the dates are hardcoded, so every run appends the same events again. After 7 daily runs, the gold has 13,426 rows for 1,918 earthquakes. Replacing the dates with "last 24 hours" and running every 15 minutes, it reached 2,300 rows for 265 events in two hours.
- An API failure does not stop the pipeline. The bronze notebook prints the error code and finishes normally; Data Factory marks the run as successful, and the silver appends the previous run's file again.
- The same quake under two ids. During the recording, an M4.5 south of Adak (Alaska) came in as `aka2026zjdtlb` and, less than an hour later, the USGS merged that origin with the national center's: the event became `us7000u86p` (M4.3) and the old id stopped coming, not even as deleted. The course gold kept both.
- Events keep changing for weeks. Of the 2,513 events in the first week of November, 87% still got some update after the first hour and 27% after 30 days; 600 of them, almost all in Alaska, had their last update exactly 31 days after the quake. Of the 870 updates in one day, 245 were for events more than 30 days old, which the API's default window does not even return.
- From the course window, 140 events were deleted later. And with `includedeleted` there are also 7 records with no time, no status and at (0, 0): ids that lost their origin in one of those merges. Left untreated, they would be earthquakes in the Gulf of Guinea.
- The `elevation` column is depth. The third coordinate of the USGS GeoJSON is depth in km, positive downward. And `type` is left out of the silver: in November, 324 of the 10,760 live events were not earthquakes (quarries, explosions, ice quakes, a landslide).
- The `sig_class` is a magnitude band. The notebook explains significance in terms of magnitude, depth, population and damage, but in 98.5% of the November events it is just `100·mag²/6.5`. Low goes up to magnitude 2.55 and High starts at 5.7; only the 160 events with felt reports or a PAGER alert fall off the curve.

![Revisions after the quake](figures/revisions.png)

## What changed from the course material

```mermaid
flowchart LR
    api[USGS API<br>updatedafter = watermark - 1 h<br>includedeleted] --> b[bronze<br>one file per run]
    b --> s[(silver<br>MERGE on id,<br>only if updated is greater)]
    s --> g[(gold<br>no deleted events and no<br>merged ids)]
    g --> sql[SQL endpoint<br>local DuckDB]
    s -. watermark: max updated .-> api
```

- The bronze requests `updatedafter` (everything that changed since the last load, from any date) instead of a date window, with `starttime=1900-01-01` and `includedeleted=true`, and writes each response to a new file under `Files/bronze/terremotos/dia=.../`. If the API does not answer 200, it raises an exception. A window over the 20 thousand event limit is split in half.
- The silver runs a MERGE on id and only replaces the row if the incoming version is more recent. Running it twice changes nothing.
- The gold is fully recomputed from the silver, without the deleted events and without ids that appear in the `ids` field of a live event updated later.
- Columns: `depth_km` instead of `elevation`, plus `event_type`, `status`, `net` and `ids`.
- The pipeline has `concurrency: 1` and `retry` on the bronze, and the silver receives the path of the file the bronze wrote (`@activity('bronze').output.result.exitValue`).

In the recording, the gold from my version matched the check query: the same 265 events, no repeated rows, no stale versions, and none of the 424 versions updated in the period was missed by the incremental requests.

## Files

| file | contents |
|---|---|
| [medallion-pipeline.ipynb](medallion-pipeline.ipynb) | the project: data from the course window, sig vs. magnitude, the course pipeline on a schedule, API failure, revisions, the two recorded hours, Delta history and the endpoint queries |
| [medallion.py](medallion.py) | the two local pipelines: `run_course` (what the course notebooks do) and `run` (incremental with MERGE) |
| [record_runs.py](record_runs.py) | queries the API in runs, like a schedule, and records the responses |
| [test_medallion.py](test_medallion.py) | fake API with the same parameters as the USGS: repetition and failure in the course pipeline, idempotency, revision, a stale version that arrives later, deleted event, old event revised, merged id, splitting over the limit, Delta history, the Fabric pipeline and the Spark flattening matching the pandas one |
| [fabric/](fabric) | `01_bronze.py`, `02_silver.py` and `03_gold.py` in Fabric notebook format, the Data Factory `pipeline.json` and `endpoint_queries.sql` in T-SQL. Not executed |
| `data/` | the course window and November 2026 downloaded on 12/23/2026, one day of updates and the nine recorded runs, as compressed JSON |

## How to run

```
pip install -r requirements.txt
python -m pytest projects/08-fabric-medallion-pipeline
jupyter lab projects/08-fabric-medallion-pipeline/medallion-pipeline.ipynb
```

The notebook does not use the network; it only reads what is in `data/`. To record other runs: `python record_runs.py data/recording --runs 9 --interval 900`. The test that compares Spark with pandas only runs with `pyspark` installed (it is skipped in CI).

## Limitations

- Nothing ran in Fabric. The behavior of the lakehouse, the pipeline and the schedule comes from the course notebooks and the documentation; what I executed was the same logic in pandas and delta-rs, and the flattening in local Spark.
- The version the course downloaded in July 2025 no longer exists in the API. What I show from the course window is how it looks today.
- Two hours of recording show repetition, id merges and same-day revisions, but no deleted event and no indexing delay. The one-hour margin on the watermark is a precaution, not something I saw happen.
- I did not budget the Fabric capacity: the Azure pricing API did not respond from my network, and I did not want to put down a number without a source.
- The Power BI report is not here. The queries that would feed it are in `endpoint_queries.sql` and run in the notebook through DuckDB.
