from pathlib import Path
import json
import numpy as np
import pandas as pd

from baseline_logistic import predict_logistic_scores
from metrics import evaluate_scores, answer_set_metrics

project_root = Path(__file__).resolve().parents[1]


def tune_dataset(dataset):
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
    targets = y[train_indices]

    trials = []
    threshold_rows = []
    best_trial = None
    best_scores = None

    print(f"\n{dataset}:")

    for C in [0.1, 1.0, 10.0]:
        validation_scores = np.full(y.shape, np.nan)

        for fold in splits["cv_folds"]:
            fit_indices = np.array(fold["fit_indices"])
            val_indices = np.array(fold["validation_indices"])

            validation_scores[val_indices] = (
                predict_logistic_scores(
                    X[fit_indices],
                    y[fit_indices],
                    X[val_indices],
                    C=C,
                )
            )

        assert np.isfinite(validation_scores[train_indices]).all()
        assert np.isnan(validation_scores[test_indices]).all()

        scores = validation_scores[train_indices]
        candidates = []

        for threshold in np.linspace(0.05, 0.95, 19):
            metrics = answer_set_metrics(
                targets,
                scores,
                threshold=float(threshold),
            )

            row = {
                "C": C,
                "threshold": float(threshold),
                **metrics,
            }
            candidates.append(row)
            threshold_rows.append(row)

        selected = max(
            candidates,
            key=lambda row: (
                row["query_f1"],
                -abs(row["threshold"] - 0.5),
            ),
        )

        metrics = evaluate_scores(
            targets,
            scores,
            threshold=selected["threshold"],
        )

        trial = {
            "C": C,
            "threshold": selected["threshold"],
            **metrics,
        }
        trials.append(trial)

        print(
            f"C={C:g}: "
            f"threshold={trial['threshold']:.2f}, "
            f"validation F1={trial['query_f1']:.4f}"
        )

        # If F1 ties exactly, retain the smaller C tested first.
        if (
            best_trial is None
            or trial["query_f1"] > best_trial["query_f1"]
        ):
            best_trial = trial
            best_scores = scores.copy()

    output_dir = (
        project_root / "results" / "logistic_tuning" / dataset
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(trials).to_csv(
        output_dir / "comparison.csv",
        index=False,
    )

    pd.DataFrame(threshold_rows).to_csv(
        output_dir / "threshold_search.csv",
        index=False,
    )

    report = {
        "dataset": dataset,
        "selection_metric": "Mean per-query validation F1",
        "evaluation": "Pooled five-fold validation predictions",
        "test_evaluated": False,
        "selected_configuration": best_trial,
    }

    with (output_dir / "selected_configuration.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=2)

    np.savez_compressed(
        output_dir / "validation_predictions.npz",
        query_indices=train_indices,
        y_true=targets,
        scores=best_scores,
    )

    print(
        f"Selected C={best_trial['C']:g}, "
        f"threshold={best_trial['threshold']:.2f}"
    )
    print("Test set remains unused.")
    print("Saved results to:", output_dir)


if __name__ == "__main__":
    tune_dataset("hinton")
    tune_dataset("alyawarra")
    