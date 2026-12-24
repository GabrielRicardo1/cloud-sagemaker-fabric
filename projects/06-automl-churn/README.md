# Project 6: AutoML for churn, from SageMaker Autopilot to a local machine

**English** · [Português](README.pt-BR.md)

In the course, 4,000 customers of a telecom carrier go to SageMaker Autopilot with a limit of 20 candidates. The job takes 34 minutes, picks an XGBoost with a validation F1 of 0.927, and the model is deployed to an `ml.m5.2xlarge` endpoint. On the 1,000 test customers, the result is 93.2% accuracy and an F1 of 0.933.

I do not use an AWS account, so I ran locally what Autopilot did under the hood in this case: a Bayesian hyperparameter search for XGBoost (Optuna), over the ranges the job itself recommended in the candidate notebook it generated, with mean F1 over 5 folds. The AWS flow is in [`sagemaker_autopilot.py`](sagemaker_autopilot.py), written with boto3 and **not executed**.

![AutoML vs. default XGBoost](figures/automl-vs-default.png)

What I found:

- The default XGBoost ties with Autopilot. With no tuning at all, on the same course split, it reaches an F1 of 0.941 on the test set, against 0.933 for Autopilot. With 1,000 test customers, the 95% interval of the F1 goes from 0.925 to 0.955, so the two are the same.
- The search over the Autopilot ranges changes the F1 in the third decimal place. With 20 trials and 5 folds, the best XGBoost gets 0.940 on the test set. On 5 folds repeated 5 times over the full dataset, it beats the default by 0.0015 of F1 on average, in 15 of 25 folds. Logistic regression stays at 0.878.
- The dataset is not the one the course page cites. The page mentions the Telco Customer Churn dataset from Kaggle; the columns are those of the churn file from the AWS examples (`datasets/tabular/synthetic/churn.txt`), which the AWS Autopilot example itself describes as synthetically generated. Churn is 50%, each state has a single area code, the phone number is practically an identifier (4,999 values in 5,000 rows) and the charges do not track the minutes (correlation of 0.67 during the day and close to zero at night).
- Autopilot turned the phone number into text. State and phone became TF-IDF. Repeating that gives 4,213 new columns and the F1 goes from 0.941 to 0.943, within the uncertainty: the model gets bigger and gains nothing.
- What matters to the model is not what separates the classes on its own. Shuffling `CustServ Calls` drops the F1 by 0.043 (the third most important column), but on its own it has an AUC of 0.51. The two plans (international and voicemail) carry no weight. This describes the synthetic generator, not real customers.
- The course notebook ends with the endpoint still running. An `ml.m5.2xlarge` costs US$ 0.461 per hour, US$ 336 per month (Price List API, us-east-1). To score a fixed test set, the cloud script uses batch transform, which only bills while it runs.
- The course's candidate listing shows 10 of 20. The API response came with candidates 11 to 20 and the code does not request the next page. The cloud script paginates.
- Of the 34-minute job, 12 minutes were training. According to the notebook's status loop, it spent 5 minutes analyzing data, 8 on feature engineering, 12 on model search and almost 8 merging reports.

![Permutation importance](figures/importance.png)

## Files

| file | contents |
|---|---|
| [automl-churn.ipynb](automl-churn.ipynb) | the project: data, models without search, search over the Autopilot ranges, comparison with repeated cross-validation, text handled like Autopilot, importance, cost |
| [churn.py](churn.py) | loading, data checks, course split, models, Optuna search over the Autopilot ranges, bootstrap, TF-IDF of state and phone, permutation importance |
| [sagemaker_autopilot.py](sagemaker_autopilot.py) | the same flow on AWS with boto3: Autopilot job with explicit F1 and a time limit, candidates with pagination, evaluation through batch transform and the model deleted at the end. Not executed; the requests are checked in the tests against the botocore service model |
| [test_churn.py](test_churn.py) | data checks, split identical to the course (2,004 and 1,996 in training, as in the Autopilot report), features, hyperparameter translation, search ranges, metrics, boto3 requests and candidate pagination |
| `data/` | the course dataset, compressed |

## Limitations

- The local search covers only the XGBoost pipelines. Autopilot also generated one with the linear learner and another with an MLP network; the candidates the course shows are almost all XGBoost, and so is the chosen one.
- Autopilot uses XGBoost 1.3 and its own preprocessing (imputation, one-hot encoding, robust scaling). Here it is XGBoost 3 on the numeric columns and the two plans as 0/1.
- The cost of the Autopilot job was not calculated: the notebook shows the total time, not the time of each training job.
- The local search time (13.5 minutes) was measured with the machine busy with other processes; it cannot be compared with the course's 34 minutes.
