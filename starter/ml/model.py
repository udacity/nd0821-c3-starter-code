from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

from starter.config import ENCODER_FILE, LABEL, LB_FILE, MODEL_FILE, RANDOM_STATE
from starter.ml.data import process_data


def train_model(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """
    Trains a machine learning model and returns it.

    Inputs
    ------
    X_train : np.ndarray
        Training data.
    y_train : np.ndarray
        Labels.
    Returns
    -------
    model : RandomForestClassifier
        Trained machine learning model.
    """
    # min_samples_leaf=5 keeps the trees small (~25x smaller file than the
    # default) without hurting test F1.
    model = RandomForestClassifier(
        min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(
    y: np.ndarray, preds: np.ndarray
) -> tuple[float, float, float]:
    """
    Validates the trained machine learning model using precision, recall, and
    F1.

    Inputs
    ------
    y : np.ndarray
        Known labels, binarized.
    preds : np.ndarray
        Predicted labels, binarized.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Run model inferences and return the predictions.

    Inputs
    ------
    model : RandomForestClassifier
        Trained machine learning model.
    X : np.ndarray
        Data used for prediction.
    Returns
    -------
    preds : np.ndarray
        Predictions from the model.
    """
    return model.predict(X)


def save_model(
    model: RandomForestClassifier,
    encoder: OneHotEncoder,
    lb: LabelBinarizer,
    model_dir: str | Path,
) -> None:
    """Save the trained model, encoder and label binarizer to `model_dir`.

    Inputs
    ------
    model : RandomForestClassifier
        Trained machine learning model.
    encoder : OneHotEncoder
        Fitted encoder for the categorical features.
    lb : LabelBinarizer
        Fitted label binarizer.
    model_dir : str | Path
        Directory to save the artifacts into (created if missing).
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / MODEL_FILE, compress=3)
    joblib.dump(encoder, model_dir / ENCODER_FILE)
    joblib.dump(lb, model_dir / LB_FILE)


def load_model(
    model_dir: str | Path,
) -> tuple[RandomForestClassifier, OneHotEncoder, LabelBinarizer]:
    """Load the model, encoder and label binarizer saved by `save_model`.

    Inputs
    ------
    model_dir : str | Path
        Directory containing the saved artifacts.
    Returns
    -------
    model : RandomForestClassifier
    encoder : OneHotEncoder
    lb : LabelBinarizer
    """
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / MODEL_FILE)
    encoder = joblib.load(model_dir / ENCODER_FILE)
    lb = joblib.load(model_dir / LB_FILE)
    return model, encoder, lb


def compute_slice_metrics(
    model: RandomForestClassifier,
    data: pd.DataFrame,
    feature: str,
    categorical_features: list[str],
    encoder: OneHotEncoder,
    lb: LabelBinarizer,
    label: str = LABEL,
) -> pd.DataFrame:
    """Compute metrics for each unique value of `feature` (held fixed).

    Inputs
    ------
    model : RandomForestClassifier
        Trained machine learning model.
    data : pd.DataFrame
        Raw (unprocessed) data including the label, e.g. the test set.
    feature : str
        Name of the categorical feature to slice on, e.g. "education".
    categorical_features : list[str]
        Categorical features, as used in training.
    encoder : OneHotEncoder
        Fitted encoder from training.
    lb : LabelBinarizer
        Fitted label binarizer from training.
    label : str
        Name of the label column (default="salary").
    Returns
    -------
    metrics : pd.DataFrame
        One row per value of `feature`, with columns
        feature, value, n_samples, precision, recall, fbeta.
    """
    rows = []
    for value in sorted(data[feature].unique()):
        slice_df = data[data[feature] == value]
        X_slice, y_slice, _, _ = process_data(
            slice_df,
            categorical_features=categorical_features,
            label=label,
            training=False,
            encoder=encoder,
            lb=lb,
        )
        preds = inference(model, X_slice)
        precision, recall, fbeta = compute_model_metrics(y_slice, preds)
        rows.append(
            {
                "feature": feature,
                "value": value,
                "n_samples": len(slice_df),
                "precision": precision,
                "recall": recall,
                "fbeta": fbeta,
            }
        )
    return pd.DataFrame(rows)
