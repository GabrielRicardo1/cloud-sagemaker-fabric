# Notebook do Fabric (Data Science), em formato .py com células "# %%".
# Não executado: não tenho conta no Fabric. É a tradução para o Fabric do que
# roda local em pipeline_mlflow_diabetes.py, com as mudanças descritas no README.
# `spark` e `display` existem só dentro do notebook do Fabric.

# %%
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

FEATURES = ["AGE", "SEX", "BMI", "BP", "S1", "S2", "S3", "S4", "S5", "S6"]
EXPERIMENTO = "dsacloudprojeto10"
MODELO_REGISTRADO = "diabetes-progressao"

# O Fabric chama mlflow.autolog() ao abrir o notebook. Com exclusive=True ele não
# grava nada nas runs abertas à mão; desligo para não haver runs duplicadas.
mlflow.autolog(disable=True)

# %%
# Mesmo caminho do curso, montado com f-string em vez de misturar f"" e %.
conta, container, pasta = "azureopendatastorage", "mlsamples", "diabetes"
caminho = f"wasbs://{container}@{conta}.blob.core.windows.net/{pasta}"
spark.conf.set(f"fs.azure.sas.{container}.{conta}.blob.core.windows.net", "")

df_spark = spark.read.parquet(caminho)
display(df_spark)

# %%
# 442 linhas: cabe no driver, o resto segue em pandas como no curso.
df = df_spark.toPandas()
assert df.shape == (442, 11)

# DataFrame em vez de .values: a assinatura do modelo leva os nomes das colunas,
# que o PREDICT usa para casar com a tabela a pontuar.
X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df["Y"], test_size=0.30, random_state=0)

# %%
mlflow.set_experiment(EXPERIMENTO)


def treinar_avaliar_modelo(modelo, nome_modelo):
    with mlflow.start_run(run_name=nome_modelo) as run:
        modelo.fit(X_train, y_train)
        p_tr, p_te = modelo.predict(X_train), modelo.predict(X_test)
        mlflow.log_param("estimator", nome_modelo)
        mlflow.log_params({k: v for k, v in modelo.get_params().items() if v is not None})
        mlflow.log_metric("training_r2_score", r2_score(y_train, p_tr))
        mlflow.log_metric("test_r2_score", r2_score(y_test, p_te))
        mlflow.log_metric("test_rmse", mean_squared_error(y_test, p_te) ** 0.5)
        # o PREDICT exige assinatura; o log_model do curso não grava nenhuma
        mlflow.sklearn.log_model(
            modelo,
            nome_modelo,
            signature=infer_signature(X_train, p_tr),
            input_example=X_train.head(3),
        )
    return run.info.run_id


treinar_avaliar_modelo(LinearRegression(), "LinearRegression")
# random_state fixo: sem ele o R² de teste da árvore muda a cada execução
treinar_avaliar_modelo(DecisionTreeRegressor(max_depth=5, random_state=0), "DecisionTreeRegressor")

# %%
exp = mlflow.get_experiment_by_name(EXPERIMENTO)
resultados = mlflow.search_runs(
    [exp.experiment_id], order_by=["start_time DESC"], max_results=2
)[["run_id", "params.estimator", "metrics.training_r2_score", "metrics.test_r2_score", "metrics.test_rmse"]]
resultados

# %%
# Melhor run pelo R² de teste, registrada no catálogo de modelos do workspace.
melhor = resultados.sort_values("metrics.test_r2_score", ascending=False).iloc[0]
versao = mlflow.register_model(f"runs:/{melhor['run_id']}/{melhor['params.estimator']}", MODELO_REGISTRADO)
print(versao.name, versao.version)

# %%
# Deploy em lote com o PREDICT (SynapseML). Aqui pontuo a própria tabela de
# entrada; num caso real seria a tabela de pacientes novos no Lakehouse.
from synapse.ml.predict import MLFlowTransformer

predict = MLFlowTransformer(
    inputCols=FEATURES,
    outputCol="progressao_prevista",
    modelName=MODELO_REGISTRADO,
    modelVersion=int(versao.version),
)
previsoes = predict.transform(df_spark)
display(previsoes.select(*FEATURES, "Y", "progressao_prevista"))

# %%
# Tabela Delta no Lakehouse anexado ao notebook.
previsoes.write.mode("overwrite").format("delta").saveAsTable("diabetes_previsoes")
