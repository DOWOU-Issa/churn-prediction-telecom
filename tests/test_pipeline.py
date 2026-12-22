import numpy as np
import pytest

from src import churn_pipeline as cp


@pytest.fixture(scope="module")
def df():
    return cp.make_demo_data(n=4000, seed=1)


def test_demo_data_has_expected_columns(df):
    assert set(cp.FEATURES + [cp.TARGET]) <= set(df.columns)
    assert 0.05 < df[cp.TARGET].mean() < 0.95


def test_split_is_disjoint_and_complete(df):
    X_train, X_val, X_test, *_ = cp.split_data(df)
    idx = [set(X.index) for X in (X_train, X_val, X_test)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert sum(len(i) for i in idx) == len(df)


def test_split_is_stratified(df):
    _, _, _, y_train, y_val, y_test = cp.split_data(df)
    rate = df[cp.TARGET].mean()
    for y in (y_train, y_val, y_test):
        assert abs(y.mean() - rate) < 0.01


def test_pipeline_handles_missing_values(df):
    X_train, X_val, _, y_train, _, _ = cp.split_data(df)
    assert X_train.isna().any().any()
    model = cp.build_model().fit(X_train, y_train)
    assert not np.isnan(model.predict_proba(X_val)).any()


def test_scaler_is_fitted_on_train_only(df):
    X_train, _, _, y_train, _, _ = cp.split_data(df)
    model = cp.build_model().fit(X_train, y_train)
    imputed = model.named_steps["imputer"].transform(X_train)
    assert np.allclose(model.named_steps["scaler"].mean_, imputed.mean(axis=0))


def test_class_weight_improves_recall(df):
    X_train, X_val, _, y_train, y_val, _ = cp.split_data(df)
    plain = cp.build_model().fit(X_train, y_train)
    balanced = cp.build_model(class_weight="balanced").fit(X_train, y_train)
    assert (cp.evaluate(balanced, X_val, y_val)["recall"]
            >= cp.evaluate(plain, X_val, y_val)["recall"])


def test_best_threshold_not_worse_than_default(df):
    X_train, X_val, _, y_train, y_val, _ = cp.split_data(df)
    model = cp.build_model().fit(X_train, y_train)
    proba = model.predict_proba(X_val)[:, 1]
    thr = cp.best_threshold(y_val, proba)
    assert 0.05 <= thr <= 0.95
    assert (cp.evaluate(model, X_val, y_val, thr)["f1"]
            >= cp.evaluate(model, X_val, y_val, 0.5)["f1"])


def test_end_to_end_on_demo_data(df):
    result = cp.run(df)
    assert result["test"]["auc"] > 0.7
    assert result["params"]["penalty"] in ("l1", "l2")
