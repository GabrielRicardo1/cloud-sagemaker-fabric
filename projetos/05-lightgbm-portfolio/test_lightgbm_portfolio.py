import urllib.error

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

import lightgbm_jumpstart as lj
import mnist_curso as mc
import retorno_carteira as rc


@pytest.fixture(scope="module")
def mnist():
    try:
        return mc.carregar()
    except (urllib.error.URLError, TimeoutError) as e:
        pytest.skip(f"sem acesso ao espelho do MNIST: {e}")


# os dados do curso são o MNIST

def test_teste_do_curso_e_o_teste_do_mnist(mnist):
    _, _, _, y_te = mnist
    assert np.bincount(y_te).tolist() == mc.CLASSES_TESTE_MNIST


def test_csv_reconstruido_igual_ao_do_curso(mnist, tmp_path):
    _, _, X_te, y_te = mnist
    assert mc.gravar_csv(X_te, y_te, tmp_path / "data.csv") == mc.CSV_CURSO["teste"]


def test_pixels_sao_multiplos_de_1_256(mnist):
    X_tr, *_ = mnist
    assert X_tr.max() == 255 / 256
    assert np.array_equal(X_tr * 256, np.round(X_tr * 256))


def test_sobra_do_treino(mnist):
    X, y = mc.carregar_sobra()
    assert X.shape == (10_000, 784) and len(y) == 10_000


# treino como no JumpStart

def test_divisao_igual_a_do_jumpstart():
    X = np.arange(1000 * 3).reshape(1000, 3).astype(float)
    y = np.arange(1000) % 10
    a, b, c, d = lj.dividir_como_jumpstart(X, y)
    assert len(b) == 800 and len(d) == 200
    # sorteio fixo: repetir dá as mesmas linhas, e treino e validação não se misturam
    assert np.array_equal(lj.dividir_como_jumpstart(X, y)[2], c)
    assert not set(a[:, 0]) & set(c[:, 0])


def test_parametros_saem_como_no_script():
    p = lj.parametros(lj.PADRAO, 10)
    assert p["objective"] == "multiclass" and p["num_class"] == 10
    assert p["metric"] == "multi_logloss"
    assert "num_boost_round" not in p and "early_stopping_rounds" not in p


def test_fracao_zero_nao_e_sorteada():
    import optuna
    t = optuna.trial.FixedTrial({"feature_fraction": 1e-3, "bagging_fraction": 0.5})
    hp = lj.sugerir(t, {k: lj.ESPACO_CURSO[k] for k in ("feature_fraction", "bagging_fraction")})
    assert hp["feature_fraction"] > 0


def test_treino_pequeno_e_f1_micro_igual_a_acuracia():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 6))
    y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0).astype(int)
    a, b, c, d = lj.dividir_como_jumpstart(X, y)
    modelo, info = lj.treinar({"num_boost_round": 60, "learning_rate": 0.1}, a, b, c, d)
    av = lj.avaliar(modelo, c, d)
    assert av["acuracia"] > 0.8
    # em classificação com um rótulo por linha, F1 micro é a acurácia
    assert av["f1_micro"] == pytest.approx(av["acuracia"])
    assert info["rodadas"] <= 60


# retorno de carteira com dado real

@pytest.fixture(scope="module")
def retornos():
    return rc.carregar_retornos()


def test_base_de_retornos(retornos):
    X, y = retornos
    assert X.shape[1] == 58
    assert X.notna().all().all() and y.notna().all()
    assert (y < 0).mean() > 0.45  # metade dos dias o Ibovespa cai


def test_carteira_conhecida_e_uma_conta(retornos):
    X, _ = retornos
    w, y = rc.carteira_conhecida(X)
    assert w.sum() == pytest.approx(1)
    m = LinearRegression().fit(X, y)
    assert np.allclose(m.coef_, w, atol=1e-10)


def test_arvore_nao_passa_do_que_viu(retornos):
    X, _ = retornos
    _, y = rc.carteira_conhecida(X)
    prev = rc.prever_fixo(rc.lgbm(), X, y)
    tr = y.index < rc.CORTE
    assert prev.max() <= y[tr].max() + 1e-9 and prev.min() >= y[tr].min() - 1e-9


def test_ibov_linear_ganha_da_arvore(retornos):
    X, y = retornos
    lin = rc.metricas(rc.prever_fixo(LinearRegression(), X, y), y)
    arv = rc.metricas(rc.prever_fixo(rc.lgbm(), X, y), y)
    jan = rc.metricas(rc.prever_janela(X, y), y)
    assert jan["rmse"] < lin["rmse"] < arv["rmse"]


def test_dias_fora_da_faixa(retornos):
    _, y = retornos
    fora, (lo, hi) = rc.fora_da_faixa(y)
    assert len(fora) == 10
    assert lo == pytest.approx(y[y.index < rc.CORTE].min())
