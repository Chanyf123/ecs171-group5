from pathlib import Path
import json
import platform

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

project_root = Path(__file__).resolve().parents[1]


def save_dataset_model(dataset):
    folder = project_root / "data" / "processed" / dataset
    tuning_dir = (
        project_root / "results" / "logistic_tuning" / dataset
    )

    with np.load(folder / "features.npz") as data:
        X = data["X"]
        y = data["y"]

    with (folder / "splits.json").open(
        encoding="utf-8"
    ) as file:
        splits = json.load(file)

    with (folder / "mappings.json").open(
        encoding="utf-8"
    ) as file:
        mappings = json.load(file)

    with (tuning_dir / "selected_configuration.json").open(
        encoding="utf-8"
    ) as file:
        selection = json.load(file)["selected_configuration"]

    train_indices = np.array(splits["train_indices"])
    test_indices = np.array(splits["test_indices"])

    assert set(train_indices).isdisjoint(test_indices)

    X_train = X[train_indices]
    y_train = y[train_indices]

    classifiers = []

    for person_index in range(y_train.shape[1]):
        labels = y_train[:, person_index]
        unique_labels = np.unique(labels)

        if len(unique_labels) == 1:
            classifiers.append(float(unique_labels[0]))
        else:
            classifier = LogisticRegression(
                C=selection["C"],
                solver="liblinear",
                max_iter=2000,
                random_state=42,
            )
            classifier.fit(X_train, labels)
            classifiers.append(classifier)

    bundle = {
        "dataset": dataset,
        "classifiers": classifiers,
        "threshold": selection["threshold"],
        "C": selection["C"],
        "mappings": mappings,
        "training_query_indices": train_indices.tolist(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
    }

    model_dir = project_root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{dataset}_logistic.joblib"
    joblib.dump(bundle, model_path, compress=3)

    # Check that the saved file can be loaded.
    loaded = joblib.load(model_path)
    assert len(loaded["classifiers"]) == y.shape[1]
    assert loaded["mappings"] == mappings
    assert loaded["threshold"] == selection["threshold"]

    print(f"\n{dataset}:")
    print("Training queries:", len(train_indices))
    print("Output classifiers/constants:", len(classifiers))
    print("Selected C:", selection["C"])
    print("Selected threshold:", selection["threshold"])
    print("Saved and reloaded:", model_path)
    print("Test set remains unused.")


if __name__ == "__main__":
    save_dataset_model("hinton")
    save_dataset_model("alyawarra")