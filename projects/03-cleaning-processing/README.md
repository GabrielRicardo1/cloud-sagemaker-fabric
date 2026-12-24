# Project 3: data cleaning with SageMaker Processing, Docker and Python

**English** · [Português](README.pt-BR.md)

A 105-row CSV with duplicates and missing names and ages goes through a SageMaker Processing Job and comes out clean for model training. In the course, the workstation environment is a container with Python, the AWS CLI and the SageMaker SDK; from inside it, one script creates the role and the bucket, and another uploads the data and launches the job on an `ml.t3.medium`.

I did it without an AWS account. What ran and where:

| part | where it ran |
|---|---|
| cleaning script, with the `/opt/ml/processing/...` folders that SageMaker mounts | locally ([`run_local.py`](run_local.py)) and in CI inside a container |
| the same script on Python 3.9 and pandas 1.1.3, the versions in the AWS scikit-learn 1.2-1 image | in CI |
| Docker image of the workstation environment | built in CI (Docker Desktop does not start on this machine) |
| role and bucket creation, upload, job submission and output download | AWS simulated by [moto](https://github.com/getmoto/moto), in the tests and in the notebook |
| the real job on AWS | did not run; the code is in [`processing_job.py`](processing_job.py) |

```mermaid
flowchart LR
    subgraph workstation[Workstation environment container]
        A[aws_setup.py<br>role and bucket] --> J[processing_job.py]
    end
    J -->|raw_data.csv<br>clean_data.py| S3[(S3)]
    J -->|create_processing_job| SM[SageMaker Processing<br>sklearn 1.2-1 image<br>ml.t3.medium]
    S3 -->|/opt/ml/processing/input| SM
    SM -->|/opt/ml/processing/output| S3
    S3 -->|cleaned_data.csv<br>report.json| J
```

## Results

- Two bugs in the course's setup script only show up under testing. `create_bucket` always passes `LocationConstraint`, and the API rejects that parameter in us-east-1 (`InvalidLocationConstraint`, reproduced in moto): in the AWS default region the project stops at bucket creation. And the policies are only attached when the role is created; if the run dies in between, the next one says "already exists" and carries on with a role that has no permissions. Both cases have a test.
- The order duplicates first, then median, changes the number. With the 5 repeated rows the median age is 46; without them, 44.5. The course already does it in the right order; a test holds that in place.
- The file has 7 null ages, but only 6 people without an age. One of the duplicates is precisely a row without an age (id 45). Counting nulls before deduplicating overstates the problem.
- Median imputation leaves a mark. The 6 ages become 44, the 44-45 bin becomes the fullest in the histogram and the standard deviation drops from 14.2 to 13.7. With 6% missing this is minor; the `idade_ausente` column lets the model know which ones were imputed.
- The job would cost less than half a cent. 5 minutes of `ml.t3.medium` come to US$ 0.004 in N. Virginia and US$ 0.0055 in São Paulo (list price, Price List API as of December 22, 2026). For 100 rows the cost is irrelevant; what weighs is waiting for SageMaker to spin up an instance for every job. Processing pays off when the data does not fit on the machine of whoever runs it or when the cleaning is a recorded step in a pipeline.

![Age distribution after cleaning, with the imputed ages highlighted](figures/imputed-age.png)

## What changed from the course material

- Job through the API, without the SDK. The course uses the SageMaker SDK 2 `ScriptProcessor`. It uploads the script to S3, declares the script as one more job input (which lands in `/opt/ml/processing/input/code`) and calls `create_processing_job`. I wrote that call directly in boto3: what the job receives is in plain view, the code does not depend on the SDK (version 3 replaced the whole API) and it can be tested on moto.
- Image 1.2-1 instead of 0.23-1. I checked in the [image repository](https://github.com/aws/sagemaker-scikit-learn-container/blob/1.2-1/requirements.txt) that it ships Python 3.9 and pandas 1.1.3. The script avoids newer syntax (a test parses it with the 3.9 grammar) and CI runs the cleaning in a container with those versions.
- Nothing hardcoded from the account. The course leaves the account id written in the bucket name and in the role ARN, in two files. Here it comes from STS.
- Least privilege. Instead of `AmazonS3FullAccess` and `AmazonSageMakerFullAccess`, a policy with what a Processing Job uses: read and write this bucket, pull the image from ECR, write logs.
- Validated output. The script writes `report.json` (counts and the median used, so inference applies the same value), rejects a repeated id with different values, which `drop_duplicates` would let through, and checks the output before writing it. If something fails, the job ends as `Failed` instead of uploading a bad CSV.
- A single Dockerfile. The course has one for Intel and another for Apple Silicon that differ in one line. Here BuildKit picks the AWS CLI installer by architecture.
- Fixed seed in the generator, so the CSV comes out the same every time.

## Files

| file | what it does |
|---|---|
| [`clean_data.py`](clean_data.py) | cleaning and validation; this is what runs inside the Processing container |
| [`make_raw_data.py`](make_raw_data.py) | generates `data/raw_data.csv` |
| [`aws_setup.py`](aws_setup.py) | creates or checks the role and the bucket |
| [`processing_job.py`](processing_job.py) | uploads data and script, creates the job, waits and downloads the output; `--prices` refreshes `data/processing_price.json` |
| [`run_local.py`](run_local.py) | runs the job on this machine with the SageMaker folder layout |
| [`cleaning-processing.ipynb`](cleaning-processing.ipynb) | the executed project, with the numbers above |
| [`test_cleaning_processing.py`](test_cleaning_processing.py) | 17 tests, the AWS ones on moto |
| [`Dockerfile`](Dockerfile) | workstation environment: Python 3.12, AWS CLI v2, boto3 and pandas |

## How to run

Without an account:

```
python make_raw_data.py
python run_local.py
python -m pytest
```

With Docker and a study AWS account:

```
docker build -t cleaning-processing .
docker run -it --rm -v ~/.aws:/root/.aws:ro cleaning-processing
python aws_setup.py
python processing_job.py
```

## Limitations

- The job never ran on AWS. The request is tested against moto, which checks field names and structure but does not start a container, does not evaluate permissions and does not return everything in `describe_processing_job`. The role's least-privilege policy, in particular, was not tested on a real account.
- The instance provisioning time, which is most of the duration of a small job, was not measured.
- The Docker image was built only in CI (amd64). The arm64 path of the Dockerfile was not tested.
- The data is synthetic and small, as in the course. The cleaning choices (median, "Desconhecido" for name) suit this file; with more missing values I would impute by group or with a model.
