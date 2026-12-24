from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sagemaker_hpo
import wine

HERE = Path(__file__).parent
DF = wine.load()


def test_data_has_6497_wines_and_1177_repeated():
    assert DF.shape == (6497, 13)
    assert DF.duplicated().sum() == 1177
    assert len(wine.drop_repeated(DF)) == 6497 - 1177


def test_no_repeated_wine_has_a_different_score():
    attrs = DF[wine.FEATURES + ["wine_type"]]
    assert not (attrs.duplicated(keep=False) & ~DF.duplicated(keep=False)).any()


def test_course_split_puts_training_copies_in_the_test_set():
    tr, va, te = wine.split_like_course(DF)
    assert (len(tr), len(va), len(te)) == (4547, 975, 975)
    assert wine.copies_in(tr, te).sum() == 251
    assert wine.copies_in(tr, va).sum() == 234


def test_without_repeats_the_test_set_has_no_copy():
    tr, va, te = wine.split_like_course(wine.drop_repeated(DF))
    assert wine.copies_in(tr, te).sum() == 0


def test_course_preparation_matches_the_saved_model():
    tr, va, te = wine.split_like_course(DF)
    (Xtr, _), (Xte, _) = wine.prepare_like_course(tr, te)
    assert Xtr[wine.FEATURES].min().min() == 0
    assert Xtr[wine.FEATURES].max().max() == pytest.approx(1)
    b = wine.load_course_model(HERE / "course-model" / "xgboost-course.json")
    assert b.num_features() == Xte.shape[1] == 13


def test_metrics_by_hand():
    m = wine.metrics([5, 6, 7], [5.4, 6.6, 7.0])
    assert m["rmse"] == pytest.approx(np.sqrt((0.16 + 0.36) / 3))
    assert m["mae_rounded"] == pytest.approx(1 / 3)  # 6.6 becomes 7
    assert m["exact_match"] == pytest.approx(2 / 3)


def test_model_translates_sagemaker_names():
    m = wine.model(wine.COURSE_BEST)
    p = m.get_params()
    assert p["n_estimators"] == 100 and p["max_depth"] == 7
    assert p["learning_rate"] == wine.COURSE_BEST["eta"]
    assert p["reg_lambda"] == wine.COURSE_BEST["lambda"]


def test_search_stays_in_the_course_space():
    tr, va, _ = wine.split_like_course(wine.drop_repeated(DF).sample(800, random_state=0))
    (Xtr, ytr), (Xva, yva) = wine.X_y(tr), wine.X_y(va)
    st = wine.search(Xtr, ytr, Xva, yva, n_trials=5)
    for name, (lo, hi) in wine.COURSE_SPACE.items():
        assert lo <= st.best_params[name] <= hi


def test_sagemaker_csv_has_the_score_first_and_no_header():
    text = sagemaker_hpo.to_sagemaker_csv(DF.head(3))
    lines = text.strip().splitlines()
    assert len(lines) == 3
    first = [float(x) for x in lines[0].split(",")]  # would break if there were a header
    assert first[0] == DF.quality.iloc[0]
    assert len(first) == 1 + len(wine.FEATURES) + 1


def test_cloud_script_split_does_not_leak():
    tr, va, te = sagemaker_hpo.split(DF)
    assert wine.copies_in(tr, te).sum() == 0 and wine.copies_in(tr, va).sum() == 0
    assert set(sagemaker_hpo.RANGES) == set(wine.COURSE_SPACE) - {"num_round"}
