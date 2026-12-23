"""O fluxo do curso no SageMaker: LightGBM do JumpStart, busca com o AMT, endpoint e avaliação.

Mesma API do curso (SDK 2.x do SageMaker, `pip install "sagemaker>=2.200,<3"`). Não foi
executado: o curso avisa que as instâncias não são gratuitas e eu não uso conta na AWS.
O que muda em relação ao notebook do curso:

- bucket com o id da conta tirado do STS, em vez de escrito no código;
- validação num canal próprio (os últimos 10.000 do MNIST de treino, que o curso não usa),
  em vez dos 20% que o script do JumpStart sorteia do treino;
- faixas da busca com rodadas suficientes: no curso, num_boost_round vai de 2 a 30, e
  a busca só consegue modelos menores que o padrão de 500;
- o endpoint é apagado num finally, mesmo se a avaliação quebrar no meio.

    python sagemaker_jumpstart.py --dados <pasta com treino/, validacao/ e teste/>
"""
import argparse
import json
from pathlib import Path

import boto3
import numpy as np

MODELO, VERSAO = "lightgbm-classification-model", "2.1.6"
INSTANCIA = "ml.m5.xlarge"

FAIXAS = {
    "learning_rate": ("continuo", 0.01, 0.3, "Logarithmic"),
    "num_boost_round": ("inteiro", 200, 3000),
    "num_leaves": ("inteiro", 15, 127),
    "feature_fraction": ("continuo", 0.3, 1.0, "Auto"),
    "bagging_fraction": ("continuo", 0.5, 1.0, "Auto"),
    "min_data_in_leaf": ("inteiro", 5, 100),
}


def faixas_sdk():
    from sagemaker.tuner import ContinuousParameter, IntegerParameter
    saida = {}
    for nome, (tipo, lo, hi, *esc) in FAIXAS.items():
        if tipo == "inteiro":
            saida[nome] = IntegerParameter(lo, hi)
        else:
            saida[nome] = ContinuousParameter(lo, hi, scaling_type=esc[0])
    return saida


def executar(pasta_dados, max_jobs=10, paralelos=2):
    import sagemaker
    from sagemaker import hyperparameters, image_uris, model_uris, script_uris
    from sagemaker.estimator import Estimator
    from sagemaker.tuner import HyperparameterTuner
    from sagemaker.utils import name_from_base

    sessao = sagemaker.Session()
    role = sagemaker.get_execution_role()
    conta = boto3.client("sts").get_caller_identity()["Account"]
    bucket = f"lightgbm-portfolio-{conta}-{sessao.boto_region_name}"
    pasta_dados = Path(pasta_dados)

    canais = {}
    for canal in ("treino", "validacao"):
        canais["training" if canal == "treino" else "validation"] = sessao.upload_data(
            str(pasta_dados / canal), bucket=bucket, key_prefix=f"dados/{canal}")

    imagem = image_uris.retrieve(region=None, framework=None, model_id=MODELO, model_version=VERSAO,
                                 image_scope="training", instance_type=INSTANCIA)
    fonte = script_uris.retrieve(model_id=MODELO, model_version=VERSAO, script_scope="training")
    artefato = model_uris.retrieve(model_id=MODELO, model_version=VERSAO, model_scope="training")
    hp = hyperparameters.retrieve_default(model_id=MODELO, model_version=VERSAO)

    estimador = Estimator(role=role, image_uri=imagem, source_dir=fonte, model_uri=artefato,
                          entry_point="transfer_learning.py", instance_count=1,
                          instance_type=INSTANCIA, max_run=3600, hyperparameters=hp,
                          output_path=f"s3://{bucket}/modelos")
    tuner = HyperparameterTuner(
        estimador, "multi_logloss", faixas_sdk(),
        [{"Name": "multi_logloss", "Regex": "val's multi_logloss: ([0-9\\.]+)"}],
        max_jobs=max_jobs, max_parallel_jobs=paralelos, objective_type="Minimize",
        base_tuning_job_name=name_from_base("lgbm-portfolio"))
    tuner.fit(canais, logs=True)

    imagem_inf = image_uris.retrieve(region=None, framework=None, image_scope="inference",
                                     model_id=MODELO, model_version=VERSAO, instance_type=INSTANCIA)
    fonte_inf = script_uris.retrieve(model_id=MODELO, model_version=VERSAO, script_scope="inference")
    preditor = tuner.deploy(initial_instance_count=1, instance_type=INSTANCIA, entry_point="inference.py",
                            image_uri=imagem_inf, source_dir=fonte_inf,
                            endpoint_name=name_from_base("lgbm-portfolio"))
    try:
        teste = np.loadtxt(pasta_dados / "teste" / "data.csv", delimiter=",")
        y, X = teste[:, 0].astype(int), teste[:, 1:]
        rt = boto3.client("sagemaker-runtime")
        prob = []
        for i in range(0, len(X), 1500):
            corpo = "\n".join(",".join(map(repr, linha)) for linha in X[i:i + 1500])
            r = rt.invoke_endpoint(EndpointName=preditor.endpoint_name, ContentType="text/csv",
                                   Body=corpo.encode())
            prob.append(np.array(json.loads(r["Body"].read())["probabilities"]))
        previsto = np.concatenate(prob).argmax(axis=1)
        return {"acuracia": float((previsto == y).mean()), "job": tuner.best_training_job()}
    finally:
        preditor.delete_model()
        preditor.delete_endpoint()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dados", required=True)
    print(executar(p.parse_args().dados))
