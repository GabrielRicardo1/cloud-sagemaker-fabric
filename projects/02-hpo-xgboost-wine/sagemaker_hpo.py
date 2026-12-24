"""A mesma busca de hiperparâmetros no SageMaker, para quem tiver conta na AWS.

Não foi executado: o projeto roda local (vinho.py + notebook) e eu não uso conta
na AWS. O fluxo é o do curso (SDK do SageMaker 2.x, XGBoost embutido,
HyperparameterTuner), com quatro mudanças:

- as linhas repetidas saem antes da divisão (no curso, 26% do teste tem cópia no treino);
- o CSV vai sem cabeçalho e com a nota na primeira coluna, que é o formato que o
  XGBoost embutido espera para text/csv;
- sem MinMaxScaler (árvore não precisa) e com uma coluna só para o tipo do vinho;
- treino em instância Spot e endpoint serverless, que só cobra quando é chamado.

    pip install -r requirements-nuvem.txt
    python sagemaker_hpo.py --bucket meu-bucket --role arn:aws:iam::123456789012:role/SageMakerRole
"""
import argparse
import io

from sklearn.model_selection import train_test_split

import vinho

# faixas do curso, nos nomes do XGBoost do SageMaker (num_round fica fixo em 100)
FAIXAS = {k: v for k, v in vinho.ESPACO_CURSO.items() if k != "num_round"}


def para_csv_sagemaker(df):
    """Nota na primeira coluna, atributos depois, sem cabeçalho e sem índice."""
    X, y = vinho.X_y(df)
    buf = io.StringIO()
    X.insert(0, "quality", y)
    X.to_csv(buf, header=False, index=False)
    return buf.getvalue()


def dividir(df, semente=42):
    """Sem as repetidas; 70% treino, 15% validação (usada pelo tuner) e 15% teste."""
    limpo = vinho.sem_duplicatas(df)
    treino, resto = train_test_split(limpo, test_size=0.3, random_state=semente)
    valid, teste = train_test_split(resto, test_size=0.5, random_state=semente)
    return treino, valid, teste


def subir(sessao, bucket, prefixo, partes):
    """Grava cada parte em s3://bucket/prefixo/<nome>.csv e devolve os caminhos."""
    caminhos = {}
    for nome, df in partes.items():
        chave = f"{prefixo}/{nome}.csv"
        sessao.boto_session.client("s3").put_object(Bucket=bucket, Key=chave, Body=para_csv_sagemaker(df))
        caminhos[nome] = f"s3://{bucket}/{chave}"
    return caminhos


def criar_tuner(sessao, role, bucket, prefixo, max_jobs=28, paralelos=4):
    from sagemaker.estimator import Estimator
    from sagemaker.image_uris import retrieve
    from sagemaker.tuner import ContinuousParameter, HyperparameterTuner, IntegerParameter

    estimador = Estimator(
        image_uri=retrieve("xgboost", region=sessao.boto_region_name, version="1.7-1"),
        role=role,
        instance_count=1,
        instance_type="ml.m5.xlarge",
        output_path=f"s3://{bucket}/{prefixo}/saida",
        sagemaker_session=sessao,
        use_spot_instances=True,  # o desconto do Spot só aparece na fatura (ver projeto 1)
        max_run=900,
        max_wait=1800,
    )
    estimador.set_hyperparameters(objective="reg:squarederror", num_round=100, eval_metric="rmse")
    faixas = {nome: (IntegerParameter if isinstance(lo, int) and isinstance(hi, int) else ContinuousParameter)(lo, hi)
              for nome, (lo, hi) in FAIXAS.items()}
    return HyperparameterTuner(
        estimator=estimador,
        objective_metric_name="validation:rmse",
        objective_type="Minimize",
        hyperparameter_ranges=faixas,
        strategy="Bayesian",
        max_jobs=max_jobs,
        max_parallel_jobs=paralelos,
    )


def implantar(estimador):
    """Endpoint serverless: sem instância ligada, cobra por requisição e duração."""
    from sagemaker.serializers import CSVSerializer
    from sagemaker.serverless import ServerlessInferenceConfig

    return estimador.deploy(
        serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=2),
        serializer=CSVSerializer(),
    )


def main():
    import sagemaker
    from sagemaker.inputs import TrainingInput

    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket")
    ap.add_argument("--role")
    ap.add_argument("--prefixo", default="vinho-hpo")
    ap.add_argument("--implantar", action="store_true")
    args = ap.parse_args()

    sessao = sagemaker.Session()
    bucket = args.bucket or sessao.default_bucket()
    role = args.role or sagemaker.get_execution_role()  # dentro do Studio a role vem sozinha

    treino, valid, teste = dividir(vinho.carregar())
    s3 = subir(sessao, bucket, args.prefixo, {"treino": treino, "valid": valid})

    tuner = criar_tuner(sessao, role, bucket, args.prefixo)
    tuner.fit({"train": TrainingInput(s3["treino"], content_type="text/csv"),
               "validation": TrainingInput(s3["valid"], content_type="text/csv")})
    print("melhor job:", tuner.best_training_job())

    if args.implantar:
        preditor = implantar(tuner.best_estimator())
        try:
            X, y = vinho.X_y(teste)
            resposta = preditor.predict(X.values).decode()
            previsto = [float(v) for v in resposta.replace(",", "\n").split()]
            print(vinho.metricas(y, previsto))
        finally:
            preditor.delete_endpoint()  # não deixar nada cobrando


if __name__ == "__main__":
    main()
