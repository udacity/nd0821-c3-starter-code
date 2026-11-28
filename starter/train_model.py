"""Train the census model, evaluate it and save the artifacts.

Run from the project root:
    uv run python -m starter.train_model
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from starter.config import (
    CAT_FEATURES,
    LABEL,
    MODEL_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SLICE_OUTPUT_PATH,
    TEST_SIZE,
)
from starter.ml import (
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    process_data,
    save_model,
    train_model,
)


def main() -> None:
    # Load the data; skipinitialspace strips the space after each comma.
    data = pd.read_csv(RAW_DATA_PATH, skipinitialspace=True)

    # Stratify so both splits keep the same share of ">50K" labels.
    train, test = train_test_split(
        data, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=data[LABEL]
    )

    # Fit the encoder and label binarizer on the training data only.
    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label=LABEL, training=True
    )
    # Reuse the fitted encoder and binarizer for the test data.
    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=CAT_FEATURES,
        label=LABEL,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    model = train_model(X_train, y_train)

    preds = inference(model, X_test)
    precision, recall, fbeta = compute_model_metrics(y_test, preds)
    print(
        f"Test set: precision={precision:.4f}  recall={recall:.4f}  "
        f"F1={fbeta:.4f}  (n={len(test)})"
    )

    save_model(model, encoder, lb, MODEL_DIR)
    print(f"Saved model, encoder and label binarizer to {MODEL_DIR}")

    # Metrics on the test set with each categorical feature held fixed.
    slices = pd.concat(
        [
            compute_slice_metrics(model, test, feature, CAT_FEATURES, encoder, lb)
            for feature in CAT_FEATURES
        ],
        ignore_index=True,
    )
    SLICE_OUTPUT_PATH.write_text(
        slices.to_string(index=False, float_format="%.4f") + "\n", encoding="utf-8"
    )
    print(f"Wrote metrics for {len(slices)} slices to {SLICE_OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
