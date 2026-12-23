import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

import pipeline_mlflow_diabetes as p


@pytest.fixture(scope="module")
def df():
    return p.carregar()


def test_parquet_bate_com_o_manifest(df):
    assert p.sha256(p.ARQUIVO) == p.SHA256
    assert df.shape == (442, 11)
    assert list(df.columns) == p.FEATURES + [p.ALVO]


def test_e_o_diabetes_do_sklearn_sem_escala(df):
    sk = load_diabetes(scaled=False, as_frame=True).frame
    np.testing.assert_allclose(df.to_numpy(dtype=float), sk.to_numpy(dtype=float))


def test_sem_linhas_repetidas_nem_zeros(df):
    assert not df.duplicated().any()
    assert not df[p.FEATURES].duplicated().any()
    assert (df > 0).all().all()


def test_divisao_do_curso(df):
    X_train, X_test, y_train, y_test = p.dividir(df)
    assert len(X_train) == 309 and len(X_test) == 133
    assert not set(X_train.index) & set(X_test.index)


def test_numeros_da_linear_na_divisao_do_curso(df):
    d = p.dividir(df)
    m = p.metricas(LinearRegression().fit(d[0], d[2]), *d)
    assert m["training_r2_score"] == pytest.approx(0.5539, abs=1e-4)
    assert m["test_r2_score"] == pytest.approx(0.3929, abs=1e-4)


def test_arvore_sem_semente_muda_de_resultado(df):
    r2 = p.r2_arvore_por_semente(df, range(20))
    assert r2.max() - r2.min() > 0.02
    assert r2.max() < 0.2


def test_arvore_nunca_ganha_da_linear(df):
    r = p.divisoes_repetidas(df, n=60)
    assert (r["linear_teste"] > r["arvore_teste"]).all()
    assert (r["arvore_treino"] > r["linear_treino"]).all()


def test_divisao_do_curso_esta_entre_as_piores_para_a_linear(df):
    r = p.divisoes_repetidas(df, n=200)
    assert (r["linear_teste"] < r.loc[0, "linear_teste"]).mean() < 0.1


def test_profundidade_mais_rasa_e_melhor(df):
    c = p.curva_profundidade(df, (2, 5, None), repeticoes=3).set_index("profundidade", drop=False)
    teste = c["teste"].to_numpy()
    assert teste[0] > teste[1] > teste[2]
    assert c["treino"].iloc[-1] == pytest.approx(1.0)


def test_duas_colunas_quase_tudo(df):
    todas = p.r2_cv(df, p.FEATURES, repeticoes=3)["teste"]
    duas = p.r2_cv(df, ["BMI", "S5"], repeticoes=3)["teste"]
    assert duas / todas > 0.88


def test_pipeline_mlflow_de_ponta_a_ponta(df, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from sklearn.tree import DecisionTreeRegressor

    monkeypatch.chdir(tmp_path)
    exp = "teste-projeto10"
    pasta = p.configurar_tracking(tmp_path / "mlflow", exp)
    try:
        d = p.dividir(df)
        p.treinar_avaliar(LinearRegression(), "LinearRegression", d, exp)
        p.treinar_avaliar(DecisionTreeRegressor(max_depth=5, random_state=0), "DecisionTreeRegressor", d, exp)

        assert len(p.runs(exp)) == 2
        melhor = p.melhor_run(exp)
        assert melhor["params.estimator"] == "LinearRegression"

        modelos = mlflow.search_logged_models(experiment_ids=[mlflow.get_experiment_by_name(exp).experiment_id],
                                              output_format="list")
        uri = next(m.model_uri for m in modelos if m.source_run_id == melhor["run_id"])
        assert mlflow.models.get_model_info(uri).signature is not None

        v = p.registrar(uri, "diabetes-progressao")
        prev = p.pontuar(d[1], "diabetes-progressao", v.version)
        esperado = LinearRegression().fit(d[0], d[2]).predict(d[1])
        np.testing.assert_allclose(prev.to_numpy(), esperado, rtol=1e-9)
        assert any((pasta / "artefatos").rglob("MLmodel"))
        assert not (tmp_path / "mlruns").exists()
    finally:
        mlflow.set_tracking_uri(None)
