"""Prepara a conta para o job: a role que o SageMaker assume e o bucket de entrada e saída.

Pode rodar quantas vezes quiser: o que já existe é conferido, não recriado.
O id da conta vem do STS, então nada fica fixo no código.

    python ambiente_aws.py
"""
import json
import time

import boto3
from botocore.exceptions import ClientError

NOME_ROLE = "SageMakerProcessing-limpeza"

CONFIANCA = {
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "sagemaker.amazonaws.com"},
        "Action": "sts:AssumeRole",
    }],
}


def politica_job(bucket):
    """Só o que um Processing Job precisa: ler e gravar no bucket, baixar a imagem e escrever log."""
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


def nome_bucket(conta, regiao):
    # nome de bucket é global na AWS; conta e região no nome evitam colisão
    return f"limpeza-processing-{conta}-{regiao}"


def garantir_bucket(s3, bucket, regiao):
    try:
        s3.head_bucket(Bucket=bucket)
        return False
    except ClientError as e:
        codigo = e.response["Error"]["Code"]
        if codigo == "403":
            raise RuntimeError(f"o bucket {bucket} existe e é de outra conta") from e
        if codigo not in ("404", "NoSuchBucket"):
            raise
    if regiao == "us-east-1":
        # na Virgínia a API recusa LocationConstraint (InvalidLocationConstraint)
        s3.create_bucket(Bucket=bucket)
    else:
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": regiao})
    return True


def garantir_role(iam, bucket, espera=10):
    criada = False
    try:
        arn = iam.get_role(RoleName=NOME_ROLE)["Role"]["Arn"]
    except iam.exceptions.NoSuchEntityException:
        arn = iam.create_role(
            RoleName=NOME_ROLE,
            AssumeRolePolicyDocument=json.dumps(CONFIANCA),
            Description="Role do SageMaker Processing para o job de limpeza",
        )["Role"]["Arn"]
        criada = True

    # a política é gravada sempre, não só na criação: se uma execução anterior
    # caiu depois do create_role, a role não fica sem permissão
    iam.put_role_policy(
        RoleName=NOME_ROLE,
        PolicyName="acesso-job-limpeza",
        PolicyDocument=json.dumps(politica_job(bucket)),
    )
    if criada and espera:
        # role nova demora alguns segundos para o SageMaker conseguir assumir
        time.sleep(espera)
    return arn, criada


def garantir_ambiente(sessao=None, espera=10):
    sessao = sessao or boto3.Session()
    regiao = sessao.region_name
    if not regiao:
        raise RuntimeError("sem região configurada (aws configure ou AWS_DEFAULT_REGION)")
    conta = sessao.client("sts").get_caller_identity()["Account"]
    bucket = nome_bucket(conta, regiao)
    bucket_novo = garantir_bucket(sessao.client("s3"), bucket, regiao)
    arn, role_nova = garantir_role(sessao.client("iam"), bucket, espera)
    return {"conta": conta, "regiao": regiao, "bucket": bucket, "role_arn": arn,
            "bucket_novo": bucket_novo, "role_nova": role_nova}


if __name__ == "__main__":
    amb = garantir_ambiente()
    print(f"bucket {amb['bucket']} ({'criado' if amb['bucket_novo'] else 'já existia'})")
    print(f"role {amb['role_arn']} ({'criada' if amb['role_nova'] else 'já existia'})")
