# Cloud data science with SageMaker and Microsoft Fabric

**English** · [Português](README.pt-BR.md)

[![tests](https://github.com/GabrielRicardo1/cloud-sagemaker-fabric/actions/workflows/tests.yml/badge.svg)](https://github.com/GabrielRicardo1/cloud-sagemaker-fabric/actions/workflows/tests.yml)

Projects from the course Cloud Computing Data Science (with Amazon SageMaker and Microsoft Fabric), one of the six in Data Science Academy's Data Scientist 4.0 program. The notebooks and charts are in Portuguese.

Same approach as in the other courses, now with training and deployment in the cloud. No project needs a cloud account to be checked: prices come from the public AWS API, and everything the course runs on SageMaker or Fabric has a version that runs locally, with the cloud code next to it.

## Projects

| # | project | techniques | what came out of it |
|---|---|---|---|
| 1 | [Architecture planning, design and budget](projects/01-architecture-budget) | Price List API, tiered pricing, Savings Plans, S3, Glue, Athena, QuickSight, Kinesis, SageMaker, Redshift Serverless, EMR Serverless, OpenSearch, Bedrock, sensitivity analysis | Three scenarios budgeted with real AWS prices and a [calculator](https://gabrielricardo1.github.io/cloud-sagemaker-fabric/projects/01-architecture-budget/calculator/) to change any assumption. In the small one, 88% is BI licensing; in the large one, 80% is the GPU endpoint, and the same Llama 70B on Bedrock costs 24 times less at the scenario's volume. For the endpoint to break even, each instance would have to serve 7,900 tokens per second nonstop. |
| 2 | [Hyperparameter search for an XGBoost](projects/02-hpo-xgboost-wine) | XGBoost, Bayesian search (Optuna in place of HyperparameterTuner), nested cross-validation, leakage through duplicate rows, safe pickle loading | The course's 28 search jobs on SageMaker end at an MSE of 0.456 and do not beat the default XGBoost: reproduced locally, the chosen hyperparameters give 0.452 against 0.451. 26% of the test set is an exact copy of training rows, and validating with the copies makes the search pick the deepest tree and promise an RMSE of 0.62 when the real error is 0.71. Without leakage, the search beats the default by 0.03. The model shipped with the material is not the one from the notebook. |
| 3 | [Data cleaning with SageMaker Processing and Docker](projects/03-cleaning-processing) | SageMaker Processing via boto3, IAM, S3, Docker, moto, the /opt/ml/processing contract, imputation | The job runs locally and in CI with the same folder layout SageMaker mounts in the container, and the account setup is tested against a simulated AWS. Testing exposed two flaws in the course's setup script: the bucket is not created in us-east-1, and an interrupted run leaves the role without permissions. The job would cost less than half a US cent; what weighs is waiting for the instance to start. |
| 4 | [Feature store with an Apache Iceberg offline store](projects/04-feature-store-iceberg) | SageMaker Feature Store via boto3, online and offline store, Apache Iceberg (pyiceberg), snapshots and compaction, point-in-time join in SQL (DuckDB locally, Athena in the cloud) | A local feature store that follows the SageMaker API rules. With a label nothing predicts (AUC 0.50 on every column), the history feature gives an AUC of 0.69 read from the online store and 0.81 in a join with `<=`; only the join with `<` gives the true 0.50. Written in 300 batches, the Iceberg table becomes dozens of times slower to read and carries 38 MB of metadata for 1.5 MB of data. The course's cleanup deletes every group in the account and leaves the data in S3. |
| 5 | [JumpStart LightGBM for a portfolio](projects/05-lightgbm-portfolio) | SageMaker JumpStart (LightGBM), automatic model tuning (AMT), endpoint, Optuna, rolling-window linear regression, B3 returns (COTAHIST), Price List API | The course's "asset returns" CSVs are MNIST: rebuilt from the public MNIST, they come out with the same SHA-256. The "pretrained model" is a 240-byte JSON, and the course's search, with at most 30 rounds, lands between 95.0% and 96.3% accuracy, below the 97.2% of the default without search. With real returns of 58 B3 stocks, the linear regression tracks the Ibovespa with an R² of 0.98, and LightGBM does not leave the range seen in training: it misses by 9 p.p. on March 12, 2020. |
| 6 | [AutoML for churn with SageMaker Autopilot](projects/06-automl-churn) | Autopilot via boto3, Bayesian search over Autopilot's ranges (Optuna), repeated cross-validation, bootstrap, permutation importance, batch transform | An untuned XGBoost, trained in seconds, gets an F1 of 0.941 on the test set where Autopilot got 0.933 after 34 minutes; searching Autopilot's ranges changes the F1 in the third decimal place. The dataset is not the Kaggle one the page cites, but the synthetic churn file from the AWS examples. The course notebook lists 10 of the 20 candidates and ends with a US$ 336 per month endpoint left running. |
| 8 | [Bronze, silver and gold pipeline in Microsoft Fabric](projects/08-fabric-medallion-pipeline) | Lakehouse, Delta Lake (delta-rs), MERGE, time travel, medallion architecture, Data Factory (pipeline with notebooks, parameters, retry and concurrency 1), SQL analytics endpoint (T-SQL, DuckDB locally), watermark-based incremental load from the USGS API | Scheduled as it is, the course pipeline appends the same events on every run: after 7 daily runs the gold table has 13,426 rows for 1,918 earthquakes, and an API failure passes as success. I recorded two hours of real calls every 15 minutes: in the middle of them USGS merged two ids of the same quake, which the course's gold counted twice. The incremental version with MERGE matched the check (265 events, no duplicates, no stale versions). 27% of events still get updates after 30 days. |
| 9 | [Dataflow Gen2 and a Power BI dashboard](projects/09-dataflow-powerbi) | Dataflow Gen2, Power Query M, DAX (ALLSELECTED, RANKX), on-premises data gateway, Fabric REST API (refresh and schedule), HTML dashboard with cross-filtering, simulation and bootstrap | The Dataflow query written in M and executed in pandas, and the report as a [dashboard](https://gabrielricardo1.github.io/cloud-sagemaker-fabric/projects/09-dataflow-powerbi/dashboard/) in PT-BR and EN with the calculations tested against the Python. The course spreadsheet is random draws: the unit price is uniform between R$ 10 and R$ 1,000 for any product (the same pair of pants goes from R$ 21 to R$ 994). Clothing leads with 26.5% of the value, but with the five categories equally likely the draw produces a leader that size 51% of the time. The scatter plot in the course report draws a single point. |
| 10 | [ML pipeline with MLflow in Microsoft Fabric](projects/10-mlflow-fabric-diabetes) | MLflow (experiments, signature, model registry), Fabric PREDICT, PySpark, Azure Open Datasets, repeated splits, depth curve | The course's tree does not beat linear regression in any of 500 train/test splits, but the lesson's split is among the worst 5% for the linear model (R² 0.39 against 0.48 on average) and makes it look like it overfits too. Without a seed, the tree gives a test R² between 0.08 and 0.14 depending on the run, and BMI with a single blood test reach 92% of the full model's R². From MLflow 3.14 on, the course's `log_model` breaks on the tree, and without a signature the model does not go into Fabric's PREDICT. |

Project 7 of the course is not in this repository.

![Cost breakdown in the three scenarios of project 1](projects/01-architecture-budget/figures/cost-by-layer.png)

![Hyperparameter search bias in project 2](projects/02-hpo-xgboost-wine/figures/search-bias.png)

![Point-in-time join in project 4](projects/04-feature-store-iceberg/figures/point-in-time-join.png)

![Ibovespa return predicted by the regression and by LightGBM in project 5](projects/05-lightgbm-portfolio/figures/ibov-predicted.png)

![Pipeline scheduling in project 8](projects/08-fabric-medallion-pipeline/figures/scheduling.png)

![Share of each category and store against the random-draw band in project 9](projects/09-dataflow-powerbi/figures/shares-vs-random.png)

![Test R² over 500 splits in project 10](projects/10-mlflow-fabric-diabetes/figures/r2-by-split.png)

## How to run

```
python -m venv .venv
.venv\Scripts\activate           # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-cloud.txt   # only for the part that runs on AWS
python -m pytest
jupyter lab
```

To reproduce the notebooks with the same package versions they were run with, install with `pip install -r requirements.txt -c constraints.txt`; the CI keeps using the latest versions.
