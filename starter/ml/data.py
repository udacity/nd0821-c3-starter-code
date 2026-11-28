import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder


def process_data(
    X: pd.DataFrame,
    categorical_features: list[str] | None = None,
    label: str | None = None,
    training: bool = True,
    encoder: OneHotEncoder | None = None,
    lb: LabelBinarizer | None = None,
) -> tuple[np.ndarray, np.ndarray, OneHotEncoder, LabelBinarizer]:
    """Process the data used in the machine learning pipeline.

    Uses one hot encoding for categorical features and a label binarizer
    for the labels. This can be used in either training or
    inference/validation.

    Note: depending on the type of model used, you may want to add in
    functionality that scales the continuous data.

    Inputs
    ------
    X : pd.DataFrame
        Dataframe containing the features and label. Columns in
        `categorical_features`
    categorical_features: list[str]
        List containing the names of the categorical features. If None, no
        features are treated as categorical (default=None)
    label : str
        Name of the label column in `X`. If None, then an empty array will be
        returned for y (default=None)
    training : bool
        Indicator if training mode or inference/validation mode.
    encoder : sklearn.preprocessing._encoders.OneHotEncoder
        Trained sklearn OneHotEncoder, only used if training=False.
    lb : sklearn.preprocessing._label.LabelBinarizer
        Trained sklearn LabelBinarizer, only used if training=False.

    Returns
    -------
    X : np.array
        Processed data.
    y : np.array
        Processed labels if labeled=True, otherwise empty np.array.
    encoder : sklearn.preprocessing._encoders.OneHotEncoder
        Trained OneHotEncoder if training is True, otherwise returns the
        encoder passed in.
    lb : sklearn.preprocessing._label.LabelBinarizer
        Trained LabelBinarizer if training is True, otherwise returns the
        binarizer passed in.
    """
    if categorical_features is None:
        categorical_features = []

    if label is not None:
        y = X[label]
        X = X.drop([label], axis=1)
    else:
        y = np.array([])

    X_categorical = X[categorical_features].values
    X_continuous = X.drop(categorical_features, axis=1)

    if training is True:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        lb = LabelBinarizer()
        X_categorical = encoder.fit_transform(X_categorical)
        y = lb.fit_transform(y.values).ravel()
    else:
        if encoder is None:
            raise ValueError("`encoder` is required when training=False.")
        X_categorical = encoder.transform(X_categorical)
        # Only binarize labels if they are present (not the case at inference).
        if label is not None:
            if lb is None:
                raise ValueError(
                    "`lb` is required when training=False and a label is given."
                )
            y = lb.transform(y.values).ravel()

    X = np.concatenate([X_continuous, X_categorical], axis=1)
    return X, y, encoder, lb
