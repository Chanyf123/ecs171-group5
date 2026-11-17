from pathlib import Path
import json
import numpy as np
import pandas as pd

from baseline_logistic import predict_logistic_scores
from metrics import evaluate_scores, answer_set_metrics

project_root = Path(__file__).resolve().parents[1]


def validate_dataset(dataset):
    folder = project_root / "data" / "processed" / dataset

    with np.load(folder / "features.npz") as data:
        X = data["X"]
        y = data["y"]

    with (folder / "splits.json").open(
        "r", encoding="utf-8"
    ) as file:
        splits = json.load(file)

    train_indices = np.array(splits["train_indices"])
    test_indices = np.array(splits["test_indices"])

    # Each training-pool query receives a prediction from a model
    # that was fitted without that query.
    validation_scores = np.full(y.shape, np.nan)

    print(f"\n{dataset}:")

    for fold in splits["cv_folds"]:
        fit_indices = np.array(fold["fit_indices"])
        val_indices = np.array(fold["validation_indices"])

        validation_scores[val_indices] = predict_logistic_scores(
            X[fit_indices],
            y[fit_indices],
            X[val_indices],
        )

        print(f"Completed fold {fold['fold']}")

    assert np.isfinite(validation_scores[train_indices]).all()
    assert np.isnan(validation_scores[test_indices]).all()

    targets = y[train_indices]
    scores = validation_scores[train_indices]

    # Select the threshold using validation predictions only.
    threshold_results = []

    for threshold in np.linspace(0.05, 0.95, 19):
        metrics = answer_set_metrics(
            targets, scores, threshold=float(threshold)
        )
        threshold_results.append({
            "threshold": float(threshold),
            **metrics,
        })

    # Prefer higher F1; break ties by choosing closer to 0.5.
    best = max(
        threshold_results,
        key=lambda row: (
            row["query_f1"],
            -abs(row["threshold"] - 0.5),
        ),
    )

    threshold = best["threshold"]
    results = evaluate_scores(targets, scores, threshold)

    output_dir = project_root / "results" / "logistic" / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(threshold_results).to_csv(
        output_dir / "threshold_search.csv",
        index=False,
    )

    report = {
        "dataset": dataset,
        "C": 1.0,
        "selected_threshold": threshold,
        "evaluation": "Pooled five-fold validation predictions",
        "test_evaluated": False,
        "validation_metrics": results,
    }

    with (output_dir / "validation_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=2)

    np.savez_compressed(
        output_dir / "validation_predictions.npz",
        query_indices=train_indices,
        y_true=targets,
        scores=scores,
    )

    print(f"Selected threshold: {threshold:.2f}")

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("Test set remains unused.")
    print("Saved results to:", output_dir)


if __name__ == "__main__":
    validate_dataset("hinton")
    validate_dataset("alyawarra")