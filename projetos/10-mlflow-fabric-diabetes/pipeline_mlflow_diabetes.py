"""Projeto 10: o pipeline de ML do Fabric rodando na máquina, com MLflow local.

O fluxo do curso (parquet do Azure Open Datasets, divisão 70/30, dois modelos
registrados no MLflow, escolha do melhor e deploy) e as contas que usei para
testar a conclusão dele.
"""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeRegressor

PASTA = Path(__file__).parent
ARQUIVO = PASTA / "dados" / "diabetes.parquet"

# arquivo único da pasta mlsamples/diabetes do Azure Open Datasets (acesso anônimo)
URL = (
    "https://azureopendatastorage.blob.core.windows.net/mlsamples/diabetes/"
    "part-00000-tid-6082354649623433283-5a3d3599-0872-4a3e-a027-bddf5f6d57ca-1951182-c000.snappy.parquet"
)
# o mesmo que está em mlsamples/diabetesManifest/manifest.json
SHA256 = "98f88e4ec183e3e6d020ec8ea418935c954abf333fbcfaa5ee1593c0f03a9edf"

FEATURES = ["AGE", "SEX", "BMI", "BP", "S1", "S2", "S3", "S4", "S5", "S6"]
ALVO = "Y"
EXPERIMENTO = "dsacloudprojeto10"


def sha256(caminho):
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def baixar(destino=ARQUIVO):
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(".tmp")
    urllib.request.urlretrieve(URL, tmp)
    if sha256(tmp) != SHA256:
        tmp.unlink()
        raise ValueError("o arquivo baixado não bate com o SHA-256 do manifest")
    tmp.replace(destino)
    return destino


def carregar(caminho=ARQUIVO):
    caminho = Path(caminho)
    if not caminho.exists():
        baixar(caminho)
    if sha256(caminho) != SHA256:
        raise ValueError(f"{caminho} não é o parquet do Azure Open Datasets")
    return pd.read_parquet(caminho)


def dividir(df, semente=0):
    """A divisão do curso: 30% para teste, random_state=0."""
    return train_test_split(df[FEATURES], df[ALVO], test_size=0.30, random_state=semente)


def metricas(modelo, X_train, X_test, y_train, y_test):
    p_tr, p_te = modelo.predict(X_train), modelo.predict(X_test)
    return {
        "training_r2_score": r2_score(y_train, p_tr),
        "test_r2_score": r2_score(y_test, p_te),
        "test_rmse": mean_squared_error(y_test, p_te) ** 0.5,
    }


def configurar_tracking(pasta=None, experimento=EXPERIMENTO, limpar=False):
    """MLflow local: banco SQLite e artefatos na mesma pasta.

    Por padrão fica na pasta temporária do sistema: no Windows, o caminho do
    repositório somado ao que o MLflow cria por baixo passa de 260 caracteres.
    """
    import shutil
    import tempfile

    import mlflow

    pasta = Path(pasta or Path(tempfile.gettempdir()) / "mlflow-projeto10")
    if limpar:
        shutil.rmtree(pasta, ignore_errors=True)
    pasta.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(pasta / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experimento) is None:
        mlflow.create_experiment(experimento, artifact_location=(pasta / "artefatos").as_uri())
    return pasta


def treinar_avaliar(modelo, nome, divisao, experimento=EXPERIMENTO):
    """A função do curso, com assinatura e exemplo de entrada no modelo salvo.

    Sem assinatura o PREDICT do Fabric não aceita o modelo. Devolve o id da run,
    a URI do modelo e as métricas.
    """
    import mlflow
    from mlflow.models import infer_signature

    X_train, X_test, y_train, y_test = divisao
    mlflow.set_experiment(experimento)
    with mlflow.start_run(run_name=nome) as run:
        modelo.fit(X_train, y_train)
        m = metricas(modelo, X_train, X_test, y_train, y_test)
        mlflow.log_param("estimator", nome)
        mlflow.log_params({k: v for k, v in modelo.get_params().items() if v is not None})
        mlflow.log_metrics(m)
        info = mlflow.sklearn.log_model(
            modelo,
            name=nome,
            signature=infer_signature(X_train, modelo.predict(X_train)),
            input_example=X_train.head(3),
            pip_requirements=requisitos(),
            **tipos_confiaveis(modelo),
        )
    return run.info.run_id, info.model_uri, m


def requisitos():
    """Lista explícita: sem ela o MLflow carrega o modelo num subprocesso para
    descobrir as dependências, o que levava minutos por modelo aqui."""
    from importlib.metadata import PackageNotFoundError, version

    reqs = [f"scikit-learn=={version('scikit-learn')}"]
    try:
        reqs.append(f"skops=={version('skops')}")
    except PackageNotFoundError:
        pass
    return reqs


def tipos_confiaveis(modelo):
    """Fora do Databricks, o MLflow 3 grava o sklearn em skops, que recusa a
    árvore sem que o tipo Tree seja declarado confiável. O modelo é nosso, então
    declaro. Versões antigas do MLflow não têm o parâmetro."""
    import inspect

    import mlflow

    if "skops_trusted_types" not in inspect.signature(mlflow.sklearn.log_model).parameters:
        return {}
    if hasattr(modelo, "tree_") or hasattr(modelo, "estimators_"):
        return {"skops_trusted_types": ["sklearn.tree._tree.Tree"]}
    return {}


def runs(experimento=EXPERIMENTO):
    import mlflow

    exp = mlflow.get_experiment_by_name(experimento)
    df = mlflow.search_runs([exp.experiment_id], order_by=["start_time DESC"])
    return df[["run_id", "params.estimator", "metrics.training_r2_score",
               "metrics.test_r2_score", "metrics.test_rmse", "start_time"]]


def melhor_run(experimento=EXPERIMENTO, metrica="test_r2_score"):
    import mlflow

    exp = mlflow.get_experiment_by_name(experimento)
    df = mlflow.search_runs([exp.experiment_id], order_by=[f"metrics.{metrica} DESC"], max_results=1)
    return df.iloc[0]


def registrar(model_uri, nome_registro):
    import mlflow

    return mlflow.register_model(model_uri, nome_registro)


def pontuar(df, nome_registro, versao):
    """O deploy em lote: carrega a versão registrada e devolve as previsões."""
    import mlflow

    modelo = mlflow.pyfunc.load_model(f"models:/{nome_registro}/{versao}")
    return pd.Series(modelo.predict(df[FEATURES]), index=df.index, name="predictions")


# --- contas para testar a conclusão do curso ---

def arvore_curso(semente=None):
    return DecisionTreeRegressor(max_depth=5, random_state=semente)


def r2_arvore_por_semente(df, sementes=range(100)):
    """O curso não fixa o random_state da árvore. Com empates entre colunas,
    a ordem sorteada muda o corte escolhido e o R² de teste."""
    X_train, X_test, y_train, y_test = dividir(df)
    out = []
    for s in sementes:
        m = arvore_curso(s).fit(X_train, y_train)
        out.append(r2_score(y_test, m.predict(X_test)))
    return pd.Series(out, index=list(sementes), name="test_r2")


def divisoes_repetidas(df, n=500):
    """Treino e teste nas n primeiras sementes da divisão 70/30."""
    linhas = []
    for s in range(n):
        X_train, X_test, y_train, y_test = dividir(df, semente=s)
        lin = LinearRegression().fit(X_train, y_train)
        arv = arvore_curso(0).fit(X_train, y_train)
        linhas.append({
            "semente": s,
            "linear_treino": r2_score(y_train, lin.predict(X_train)),
            "linear_teste": r2_score(y_test, lin.predict(X_test)),
            "arvore_treino": r2_score(y_train, arv.predict(X_train)),
            "arvore_teste": r2_score(y_test, arv.predict(X_test)),
        })
    return pd.DataFrame(linhas).set_index("semente")


def curva_profundidade(df, profundidades=(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, None), repeticoes=20):
    """R² médio de treino e teste da árvore em validação cruzada 5 x repeticoes."""
    cv = RepeatedKFold(n_splits=5, n_repeats=repeticoes, random_state=0)
    linhas = []
    for d in profundidades:
        r = cross_validate(DecisionTreeRegressor(max_depth=d, random_state=0), df[FEATURES], df[ALVO],
                           cv=cv, scoring="r2", return_train_score=True)
        linhas.append({"profundidade": d, "treino": r["train_score"].mean(), "teste": r["test_score"].mean()})
    return pd.DataFrame(linhas)


def r2_cv(df, colunas, modelo=None, repeticoes=20):
    cv = RepeatedKFold(n_splits=5, n_repeats=repeticoes, random_state=0)
    r = cross_validate(modelo or LinearRegression(), df[list(colunas)], df[ALVO], cv=cv,
                       scoring="r2", return_train_score=True)
    return {"treino": r["train_score"].mean(), "teste": r["test_score"].mean(), "dp_teste": r["test_score"].std()}
