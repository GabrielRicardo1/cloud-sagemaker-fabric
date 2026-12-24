# Project 10: ML pipeline with MLflow on Microsoft Fabric

**English** · [Português](README.pt-BR.md)

In the course, the whole pipeline lives in a Fabric notebook. It reads a public parquet file from Azure Open Datasets and predicts diabetes progression one year after the visit, from age, sex, BMI, blood pressure and six blood tests. It then trains a linear regression and a depth-5 decision tree, logs both as runs of an MLflow experiment, compares train and test R², picks the best one and deploys it. The lesson of the class is overfitting: the tree does well on training and poorly on test.

I ran the same flow on my machine, with a local MLflow (SQLite database and model registry). The Fabric code is in [`fabric/project10_fabric.py`](fabric/project10_fabric.py) and **was not executed**, because I do not have a Fabric account.

![Test R² over 500 different splits](figures/r2-by-split.png)

## Results

- The data is scikit-learn's `load_diabetes`. The Azure `mlsamples/diabetes` folder holds a single 13.5 KB parquet file with the 442 patients from the LARS paper (Efron, Hastie, Johnstone and Tibshirani, 2004), unstandardized and identical, value by value, to the dataset that ships with scikit-learn. The SHA-256 matches the manifest Azure itself publishes. There are no duplicate rows and no zeros standing in for missing data.
- The course conclusion holds, but its split is atypical. Over 500 70/30 splits, the tree never beats the linear model on test. However, the split with `random_state=0` is among the worst 5% for the linear model: test R² of 0.39, when the average is 0.48. The gap between train and test for the linear model on that split is 0.16, against 0.04 on average. Looking only at the number from the class, the linear model seems to overfit as well. It does not: with 10 coefficients for 309 patients, that gap comes almost entirely from the draw.
- The course tree gives a different number on every run. `DecisionTreeRegressor(max_depth = 5)` without `random_state` shuffles the column order, and when two splits tie, the first one wins. On the same train/test split, the test R² ranges from 0.08 to 0.14 depending on the seed, with 47 different values over 100 seeds. The two times I ran the original function, I got 0.094 and 0.105.
- The best tree is shallow and still loses. In 5 x 20 cross-validation, the tree reaches its highest test R² at depth 2 (0.33). At the course's depth of 5 it drops to 0.24 and, with no limit, it turns negative (-0.13), worse than predicting the mean for everyone. The linear model gets 0.48 in the same validation.
- Almost all the signal is in two columns. BMI and S5 (probably the log of triglycerides) alone give an R² of 0.44, 92% of the model with all ten. Regularizing with Ridge changes nothing. In absolute error, the linear model misses by 55.7 progression points on the course split, against 71.4 for someone guessing the training mean. On a scale from 25 to 346, it is a weak model, and switching algorithms does not help: Ridge ties and every tree falls below.
- With the current MLflow, the course's `log_model` breaks on the tree. From 3.14 on, outside Databricks, MLflow saves scikit-learn models in the skops format, which rejects the tree's `Tree` object unless it is declared trusted. I checked the packages: up to 3.13 the default was cloudpickle. The tree run ends up FAILED, but with the metrics already logged. On Fabric, the MLflow version that ships with the runtime is what counts, and I did not check which one it is.
- According to the documentation, the model as the course saves it cannot be used with PREDICT. PREDICT, Fabric's batch deployment, requires an MLflow model with a signature, and the course's `log_model` does not save one. The autolog Fabric turns on by itself uses `exclusive=True`, which logs nothing to runs opened with `mlflow.start_run()`. I tested the same call here: the runs come out with only the `estimator` parameter and the two metrics.

![Tree train and test by depth](figures/depth-curve.png)

## What changed from the course material

The flow is the same: parquet, 70/30 split with seed 0, two models, the `dsacloudprojeto10` experiment, selection by test R², registration and deployment. Changes:

- `X` and `y` as DataFrames instead of `.values`, so the model signature keeps the column names, which PREDICT uses to match the table;
- `log_model` with `signature` and `input_example`, and the `Tree` type declared trusted when MLflow has the `skops_trusted_types` parameter;
- `random_state=0` on the tree;
- RMSE and the hyperparameters of each model are also logged to MLflow;
- the course chart draws the train and test bars at the same position, one on top of the other; here they sit side by side ([`figures/course-train-test.png`](figures/course-train-test.png));
- on Fabric, `mlflow.autolog(disable=True)` at the start, the best model chosen in code, registration with `mlflow.register_model` and deployment with `MLFlowTransformer` writing the predictions to a Delta table.

The local deployment is the batch equivalent: load `models:/diabetes-progressao/<version>` from the registry and score a table. The test checks that the model loaded from the registry returns the same predictions as the model trained in memory.

## Files

| file | what it does |
|---|---|
| [`mlflow-diabetes.ipynb`](mlflow-diabetes.ipynb) | the executed project: data, the course flow in MLflow, the checks, registration and deployment |
| [`pipeline_mlflow_diabetes.py`](pipeline_mlflow_diabetes.py) | download with SHA-256, split, training with MLflow, selection, registration, scoring and the calculations for the repeated splits and the depth curve |
| [`fabric/project10_fabric.py`](fabric/project10_fabric.py) | the Fabric notebook, with Spark, the workspace MLflow and PREDICT (not executed) |
| [`test_pipeline_mlflow_diabetes.py`](test_pipeline_mlflow_diabetes.py) | 11 tests: parquet identical to the manifest and to scikit-learn, numbers from the course split, tree without a seed, repeated splits, depth curve and the end-to-end MLflow pipeline on a temporary tracking store |
| `data/diabetes.parquet` | the Azure Open Datasets file, versioned because it is 13.5 KB |

## How to run

```
python -m pytest
jupyter lab mlflow-diabetes.ipynb
```

On every run, the notebook recreates a local MLflow in `<temp folder>/mlflow-project10`, with the SQLite database and the artifacts. It stays outside the repository because, on Windows, the folder path plus what MLflow creates underneath went over the 260-character limit. To see the experiment and the registry in the MLflow UI:

```
mlflow ui --backend-store-uri sqlite:///<temp folder>/mlflow-project10/mlflow.db
```

## Limitations

- Nothing ran on Fabric. The file in `fabric/` is the translation of the local flow to the Fabric notebook, with the PREDICT API taken from the Microsoft documentation; I do not know whether it runs without adjustments.
- The claim about Fabric's autolog combines two things: what the documentation says about the default call and the behavior of `exclusive=True` tested on the local MLflow. I did not see it happen in a workspace.
- 442 patients is too few for any clinical conclusion. The project is about the pipeline and the comparison between models; no number here is meant to guide treatment.
