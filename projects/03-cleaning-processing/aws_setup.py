"""Prepares the account for the job: the role SageMaker assumes and the input and output bucket.

Safe to run any number of times: what already exists is checked, not recreated.
The account id comes from STS, so nothing is hardcoded.

    python aws_setup.py
"""
import json
import time

import boto3
from botocore.exceptions import ClientError

ROLE_NAME = "SageMakerProcessing-limpeza"

TRUST_POLICY = {
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "sagemaker.amazonaws.com"},
        "Action": "sts:AssumeRole",
    }],
}


def job_policy(bucket):
    """Only what a Processing Job needs: read and write the bucket, pull the image and write logs."""
    return {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": ["s3:ListBucket"],
             "Resource": f"arn:aws:s3:::{bucket}"},
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
             "Resource": f"arn:aws:s3:::{bucket}/*"},
            {"Effect": "Allow",
             "Action": ["ecr:GetAuthorizationToken", "ecr:BatchCheckLayerAvailability",
                        "ecr:GetDownloadUrlForLayer", "ecr:BatchGetImage"],
             "Resource": "*"},
            {"Effect": "Allow",
             "Action": ["logs:CreateLogGroup", "logs:CreateLogStream",
                        "logs:PutLogEvents", "logs:DescribeLogStreams"],
             "Resource": "arn:aws:logs:*:*:log-group:/aws/sagemaker/ProcessingJobs*"},
            {"Effect": "Allow", "Action": ["cloudwatch:PutMetricData"], "Resource": "*"},
        ],
    }


def bucket_name(account, region):
    # bucket names are global in AWS; account and region in the name avoid collisions
    return f"limpeza-processing-{account}-{region}"


def ensure_bucket(s3, bucket, region):
    try:
        s3.head_bucket(Bucket=bucket)
        return False
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code == "403":
            raise RuntimeError(f"bucket {bucket} exists and belongs to another account") from e
        if code not in ("404", "NoSuchBucket"):
            raise
    if region == "us-east-1":
        # in N. Virginia the API rejects LocationConstraint (InvalidLocationConstraint)
        s3.create_bucket(Bucket=bucket)
    else:
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region})
    return True


def ensure_role(iam, bucket, wait=10):
    created = False
    try:
        arn = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
    except iam.exceptions.NoSuchEntityException:
        arn = iam.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(TRUST_POLICY),
            Description="SageMaker Processing role for the cleaning job",
        )["Role"]["Arn"]
        created = True

    # the policy is always written, not only on creation: if an earlier run
    # died right after create_role, the role is not left without permissions
    iam.put_role_policy(
        RoleName=ROLE_NAME,
        PolicyName="acesso-job-limpeza",
        PolicyDocument=json.dumps(job_policy(bucket)),
    )
    if created and wait:
        # a new role takes a few seconds before SageMaker can assume it
        time.sleep(wait)
    return arn, created


def ensure_environment(session=None, wait=10):
    session = session or boto3.Session()
    region = session.region_name
    if not region:
        raise RuntimeError("no region configured (aws configure or AWS_DEFAULT_REGION)")
    account = session.client("sts").get_caller_identity()["Account"]
    bucket = bucket_name(account, region)
    new_bucket = ensure_bucket(session.client("s3"), bucket, region)
    arn, new_role = ensure_role(session.client("iam"), bucket, wait)
    return {"account": account, "region": region, "bucket": bucket, "role_arn": arn,
            "new_bucket": new_bucket, "new_role": new_role}


if __name__ == "__main__":
    env = ensure_environment()
    print(f"bucket {env['bucket']} ({'created' if env['new_bucket'] else 'already existed'})")
    print(f"role {env['role_arn']} ({'created' if env['new_role'] else 'already existed'})")
