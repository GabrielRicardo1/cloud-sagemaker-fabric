# Project 2: hyperparameter search for an XGBoost, from SageMaker to the local machine

**English** · [Português](README.pt-BR.md)

Predict the quality score of Portuguese wines (from 3 to 9) from 11 chemical measurements, using the white and red wine datasets from [UCI](https://archive.ics.uci.edu/dataset/186/wine+quality). In the course, the data goes to S3 and SageMaker runs 28 Bayesian hyperparameter search jobs for XGBoost (`HyperparameterTuner`); the final model has an MSE of 0.456 with the prediction rounded.

I do not use an AWS account, so I ran everything locally: the SageMaker search became an Optuna study (also Bayesian, TPE), over the same hyperparameter space and with the same metric. The equivalent SageMaker flow is in [`sagemaker_hpo.py`](sagemaker_hpo.py), written and **not executed**.

![Training copies in the test set](figures/leakage.png)

What changed relative to the material:

- The search did not beat the default XGBoost. Reproducing the course's pipeline, the hyperparameters the tuner picked give a rounded MSE of 0.452 (mean of 10 seeds; the course reports 0.456). XGBoost with the default parameters gives 0.451.
- 18% of the dataset is repeated rows, and 26% of the course's test set has an exact copy in training. There are 1,177 rows identical to others (same measurements, same type, same score). On the 251 test rows with a copy, the model gets the exact score right 95% of the time; on the other 724, 54%.
- Validation with copies pushes the search toward deep trees and promises an error that does not materialize. Repeating the course's search with 8 seeds, it picks `max_depth` 7 (the top of the range) in 7 out of 8 runs with the copies, and stays at 4 or 5 in 7 out of 8 runs without them. With the copies, validation shows an RMSE of 0.62 and the model delivers 0.71 on wines outside training; without them, 0.70 and 0.70.
- Without leakage, the search helps, a little. In nested cross-validation on the dataset without repeats (5 folds x 2, a new search inside each fold), the search beats the default XGBoost in all 10 folds, by 0.03 of RMSE (0.697 against 0.726). Predicting the mean gives 0.880.
- Rounding makes the course's metric worse. Without rounding, the MSE on the same test set is 0.392; with rounding, 0.452.
- The model shrinks everything toward 6. The very good and very bad wines, which are the ones that matter, are exactly the ones it does not separate. With 5 wines scored 9 and 30 scored 3 in the whole dataset, no hyperparameter fixes this.
- The `xgboost-model` that comes with the material is not the notebook's model. It has the default hyperparameters stored, has a higher error on training (MSE 0.50) than the course's model has on test, and disagrees with the predictions the notebook prints. With it, the rounded MSE would be 0.635.
- The cloud was not needed at this size. The 28 trials take about 20 seconds locally; on SageMaker they took seven and a half minutes, almost all of it spinning up containers, at about 10 to 20 cents in instance time (US$ 0.23 per hour for `ml.m5.xlarge`, the Price List API price used in [project 1](../01-architecture-budget)).

![Search bias](figures/search-bias.png)

![Nested validation](figures/nested-validation.png)

## How I opened the course's model

The `xgboost-model` is a Python pickle. Opening a pickle with `pickle.load` executes code, so I did not open it. The pickle only references `xgboost.core.Booster` and `bytearray` and stores the model bytes; I read the opcodes with `pickletools` and extracted the bytes without executing anything. The format is XGBoost 1.x serialization, which version 3 no longer reads, so I converted it to JSON in a separate environment with XGBoost 1.7. The result is in `course-model/xgboost-course.json`.

## Files

| file | contents |
|---|---|
| [hpo-xgboost-wine.ipynb](hpo-xgboost-wine.ipynb) | the project: data, reproduction of the course, the material's model, leakage, local search, search bias, nested validation, errors by score |
| [wine.py](wine.py) | loading, repeated rows, the course's split and preparation, XGBoost with SageMaker names, metrics, search with Optuna, the bias experiment and nested validation |
| [sagemaker_hpo.py](sagemaker_hpo.py) | the same flow on SageMaker (SDK 2.x): CSV on S3 without a header, `HyperparameterTuner` with the course's ranges on Spot, serverless endpoint deleted at the end. Not executed on AWS; I checked with SDK 2.257 that the estimator and the tuner build with these arguments (image `sagemaker-xgboost:1.7-1`, ranges and objective the same as the course's) |
| [test_wine.py](test_wine.py) | count of repeated rows, copies in the course's split, clean split, preparation compatible with the saved model, metrics, translation of hyperparameter names, search space, SageMaker CSV format |
| `data/` | the two UCI datasets (CC BY 4.0) |
| `course-model/xgboost-course.json` | the model that came with the material, converted |

## Limitations

- The local search uses XGBoost 3 with `tree_method="hist"`; the course's container uses XGBoost 1.2. The reproduction matches on average (0.452 against 0.456), but not row by row.
- Optuna and the SageMaker tuner are both Bayesian, but they are not the same algorithm, so the 28 trials do not sample the same points.
- The SageMaker cost is estimated: the billed time of each job does not appear in the course's notebook, only the total wall-clock time.
