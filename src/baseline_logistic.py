from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import LogisticRegression

from metrics import evaluate_scores

project_root = Path(__file__).resolve().parents[1]


def predict_logistic_scores(X_train, y_train, X_validation, C=1.0):
    scores = np.zeros(
        (len(X_validation), y_train.shape[1]),
        dtype=float,
    )

    for person_index in range(y_train.shape[1]):
        labels = y_train[:, person_index]
        unique_labels = np.unique(labels)

        # Some people may have no positive examples in this fold.
        # A constant target does not need a classifier.
        if len(unique_labels) == 1:
            scores[:, person_index] = unique_labels[0]
            continue

        model = LogisticRegression(
            C=C,
            solver="liblinear",
            max_iter=2000,
            random_state=42,
        )

        model.fit(X_train, labels)

        positive_column = np.flatnonzero(model.classes_ == 1)[0]
        scores[:, person_index] = model.predict_proba(
            X_validation
        )[:, positive_column]

    return scores


def check_first_fold(dataset):
    folder = project_root / "data" / "processed" / dataset

    with np.load(folder / "features.npz") as data:
        X = data["X"]
        y = data["y"]

    with (folder / "splits.json").open(
        "r", encoding="utf-8"
    ) as file:
        splits = json.load(file)

    fold = splits["cv_folds"][0]
    fit_indices = np.array(fold["fit_indices"])
    validation_indices = np.array(fold["validation_indices"])

    scores = predict_logistic_scores(
        X[fit_indices],
        y[fit_indices],
        X[validation_indices],
    )

    results = evaluate_scores(
        y[validation_indices],
        scores,
        threshold=0.5,
    )

    print(f"\n{dataset}: first validation fold")
    print("Fit queries:", len(fit_indices))
    print("Validation queries:", len(validation_indices))

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    check_first_fold("hinton")
    check_first_fold("alyawarra")