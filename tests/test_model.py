"""Unit tests for the ML functions in starter.ml."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

from starter.ml import (
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    load_model,
    process_data,
    save_model,
    train_model,
)

CAT_FEATURES = ["workclass", "sex"]
LABEL = "salary"


@pytest.fixture
def data() -> pd.DataFrame:
    """Small dataset with the same kind of columns as the census data."""
    rng = np.random.default_rng(0)
    n = 60
    return pd.DataFrame(
        {
            "age": rng.integers(18, 70, n),
            "hours-per-week": rng.integers(10, 60, n),
            "workclass": rng.choice(["Private", "State-gov", "Self-emp"], n),
            "sex": rng.choice(["Male", "Female"], n),
            LABEL: rng.choice(["<=50K", ">50K"], n),
        }
    )


@pytest.fixture
def processed(data):
    """Data processed in training mode: X, y, encoder, lb."""
    return process_data(data, categorical_features=CAT_FEATURES, label=LABEL)


@pytest.fixture
def model(processed) -> RandomForestClassifier:
    X, y, _, _ = processed
    return train_model(X, y)


def test_process_data_training(data, processed):
    X, y, encoder, lb = processed

    assert isinstance(X, np.ndarray)
    assert isinstance(encoder, OneHotEncoder)
    assert isinstance(lb, LabelBinarizer)
    assert X.shape[0] == y.shape[0] == len(data)
    # 2 numeric columns + 3 workclass + 2 sex one-hot columns.
    assert X.shape[1] == 2 + 3 + 2
    assert set(np.unique(y)) <= {0, 1}


def test_process_data_inference_reuses_encoder(data, processed):
    X_train, _, encoder, lb = processed

    X, y, _, _ = process_data(
        data.drop(columns=LABEL),
        categorical_features=CAT_FEATURES,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    np.testing.assert_array_equal(X, X_train)
    assert y.size == 0  # no label at inference


def test_process_data_inference_requires_encoder(data):
    with pytest.raises(ValueError, match="encoder"):
        process_data(data, categorical_features=CAT_FEATURES, training=False)


def test_train_model_returns_fitted_model(model):
    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "classes_")  # only set after fit


def test_inference_returns_one_binary_prediction_per_row(processed, model):
    X, _, _, _ = processed

    preds = inference(model, X)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (X.shape[0],)
    assert set(np.unique(preds)) <= {0, 1}


def test_compute_model_metrics_known_values():
    y = np.array([1, 1, 0, 0])
    preds = np.array([1, 0, 1, 0])  # 1 TP, 1 FN, 1 FP

    precision, recall, fbeta = compute_model_metrics(y, preds)

    for value in (precision, recall, fbeta):
        assert isinstance(value, float)
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert fbeta == pytest.approx(0.5)


def test_save_and_load_model_round_trip(tmp_path, processed, model):
    X, _, encoder, lb = processed

    save_model(model, encoder, lb, tmp_path)
    loaded_model, loaded_encoder, loaded_lb = load_model(tmp_path)

    np.testing.assert_array_equal(inference(loaded_model, X), inference(model, X))
    assert loaded_encoder.categories_[0].tolist() == encoder.categories_[0].tolist()
    assert loaded_lb.classes_.tolist() == lb.classes_.tolist()


def test_compute_slice_metrics_one_row_per_value(data, processed, model):
    _, _, encoder, lb = processed

    slices = compute_slice_metrics(model, data, "workclass", CAT_FEATURES, encoder, lb)

    assert isinstance(slices, pd.DataFrame)
    assert sorted(slices["value"]) == sorted(data["workclass"].unique())
    assert slices["n_samples"].sum() == len(data)
    for column in ("precision", "recall", "fbeta"):
        assert slices[column].between(0, 1).all()
