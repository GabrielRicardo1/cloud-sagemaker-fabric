# Fabric notebook (Data Science), saved as .py with "# %%" cells.
# Not executed: I have no Fabric account. It is the Fabric translation of what
# runs locally in pipeline_mlflow_diabetes.py, with the changes described in the README.
# `spark` and `display` exist only inside the Fabric notebook.

# %%
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

FEATURES = ["AGE", "SEX", "BMI", "BP", "S1", "S2", "S3", "S4", "S5", "S6"]
EXPERIMENT = "dsacloudprojeto10"
REGISTERED_MODEL = "diabetes-progressao"

# Fabric calls mlflow.autolog() when the notebook opens. With exclusive=True it
# logs nothing to runs opened by hand; I turn it off to avoid duplicate runs.
mlflow.autolog(disable=True)

# %%
# Same path as the course, built with an f-string instead of mixing f"" and %.
account, container, folder = "azureopendatastorage", "mlsamples", "diabetes"
path = f"wasbs://{container}@{account}.blob.core.windows.net/{folder}"
spark.conf.set(f"fs.azure.sas.{container}.{account}.blob.core.windows.net", "")

df_spark = spark.read.parquet(path)
display(df_spark)

# %%
# 442 rows: fits in the driver, the rest continues in pandas as in the course.
df = df_spark.toPandas()
assert df.shape == (442, 11)

# DataFrame instead of .values: the model signature keeps the column names,
# which PREDICT uses to match the table being scored.
X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df["Y"], test_size=0.30, random_state=0)

# %%
mlflow.set_experiment(EXPERIMENT)


def train_evaluate_model(model, model_name):
    with mlflow.start_run(run_name=model_name) as run:
        model.fit(X_train, y_train)
        p_tr, p_te = model.predict(X_train), model.predict(X_test)
        mlflow.log_param("estimator", model_name)
        mlflow.log_params({k: v for k, v in model.get_params().items() if v is not None})
        mlflow.log_metric("training_r2_score", r2_score(y_train, p_tr))
        mlflow.log_metric("test_r2_score", r2_score(y_test, p_te))
        mlflow.log_metric("test_rmse", mean_squared_error(y_test, p_te) ** 0.5)
        # PREDICT requires a signature; the course's log_model does not save one
        mlflow.sklearn.log_model(
            model,
            model_name,
            signature=infer_signature(X_train, p_tr),
            input_example=X_train.head(3),
        )
    return run.info.run_id


train_evaluate_model(LinearRegression(), "LinearRegression")
# fixed random_state: without it the tree's test R² changes on every run
train_evaluate_model(DecisionTreeRegressor(max_depth=5, random_state=0), "DecisionTreeRegressor")

# %%
exp = mlflow.get_experiment_by_name(EXPERIMENT)
results = mlflow.search_runs(
    [exp.experiment_id], order_by=["start_time DESC"], max_results=2
)[["run_id", "params.estimator", "metrics.training_r2_score", "metrics.test_r2_score", "metrics.test_rmse"]]
results

# %%
# Best run by test R², registered in the workspace model catalog.
best = results.sort_values("metrics.test_r2_score", ascending=False).iloc[0]
version = mlflow.register_model(f"runs:/{best['run_id']}/{best['params.estimator']}", REGISTERED_MODEL)
print(version.name, version.version)

# %%
# Batch deployment with PREDICT (SynapseML). Here I score the input table itself;
# in a real case it would be the table of new patients in the Lakehouse.
from synapse.ml.predict import MLFlowTransformer

predict = MLFlowTransformer(
    inputCols=FEATURES,
    outputCol="progressao_prevista",
    modelName=REGISTERED_MODEL,
    modelVersion=int(version.version),
)
predictions = predict.transform(df_spark)
display(predictions.select(*FEATURES, "Y", "progressao_prevista"))

# %%
# Delta table in the Lakehouse attached to the notebook.
predictions.write.mode("overwrite").format("delta").saveAsTable("diabetes_previsoes")
