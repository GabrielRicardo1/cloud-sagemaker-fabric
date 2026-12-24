from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sagemaker_hpo
import vinho

AQUI = Path(__file__).parent
DF = vinho.carregar()


def test_base_tem_6497_vinhos_e_1177_repetidos():
    assert DF.shape == (6497, 13)
    assert DF.duplicated().sum() == 1177
    assert len(vinho.sem_duplicatas(DF)) == 6497 - 1177


def test_nenhum_vinho_repetido_tem_nota_diferente():
    attrs = DF[vinho.ATRIBUTOS + ["tipo"]]
    assert not (attrs.duplicated(keep=False) & ~DF.duplicated(keep=False)).any()


def test_divisao_do_curso_poe_copias_do_treino_no_teste():
    tr, va, te = vinho.dividir_curso(DF)
    assert (len(tr), len(va), len(te)) == (4547, 975, 975)
    assert vinho.copias_em(tr, te).sum() == 251
    assert vinho.copias_em(tr, va).sum() == 234


def test_sem_repetidas_o_teste_nao_tem_copia():
    tr, va, te = vinho.dividir_curso(vinho.sem_duplicatas(DF))
    assert vinho.copias_em(tr, te).sum() == 0


def test_preparo_do_curso_bate_com_o_modelo_salvo():
    tr, va, te = vinho.dividir_curso(DF)
    (Xtr, _), (Xte, _) = vinho.preparar_curso(tr, te)
    assert Xtr[vinho.ATRIBUTOS].min().min() == 0
    assert Xtr[vinho.ATRIBUTOS].max().max() == pytest.approx(1)
    b = vinho.carregar_modelo_curso(AQUI / "modelo-curso" / "xgboost-curso.json")
    assert b.num_features() == Xte.shape[1] == 13


def test_metricas_na_mao():
    m = vinho.metricas([5, 6, 7], [5.4, 6.6, 7.0])
    assert m["rmse"] == pytest.approx(np.sqrt((0.16 + 0.36) / 3))
    assert m["mae_arredondado"] == pytest.approx(1 / 3)  # 6,6 vira 7
    assert m["acerto_exato"] == pytest.approx(2 / 3)


def test_modelo_traduz_os_nomes_do_sagemaker():
    m = vinho.modelo(vinho.MELHORES_CURSO)
    p = m.get_params()
    assert p["n_estimators"] == 100 and p["max_depth"] == 7
    assert p["learning_rate"] == vinho.MELHORES_CURSO["eta"]
    assert p["reg_lambda"] == vinho.MELHORES_CURSO["lambda"]


def test_busca_respeita_o_espaco_do_curso():
    tr, va, _ = vinho.dividir_curso(vinho.sem_duplicatas(DF).sample(800, random_state=0))
    (Xtr, ytr), (Xva, yva) = vinho.X_y(tr), vinho.X_y(va)
    est = vinho.buscar(Xtr, ytr, Xva, yva, n_trials=5)
    for nome, (lo, hi) in vinho.ESPACO_CURSO.items():
        assert lo <= est.best_params[nome] <= hi


def test_csv_do_sagemaker_tem_nota_na_frente_e_nao_tem_cabecalho():
    texto = sagemaker_hpo.para_csv_sagemaker(DF.head(3))
    linhas = texto.strip().splitlines()
    assert len(linhas) == 3
    primeira = [float(x) for x in linhas[0].split(",")]  # quebraria se houvesse cabeçalho
    assert primeira[0] == DF.quality.iloc[0]
    assert len(primeira) == 1 + len(vinho.ATRIBUTOS) + 1


def test_divisao_do_script_de_nuvem_nao_vaza():
    tr, va, te = sagemaker_hpo.dividir(DF)
    assert vinho.copias_em(tr, te).sum() == 0 and vinho.copias_em(tr, va).sum() == 0
    assert set(sagemaker_hpo.FAIXAS) == set(vinho.ESPACO_CURSO) - {"num_round"}
