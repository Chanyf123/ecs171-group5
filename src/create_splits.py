from pathlib import Path
import json
import numpy as np
from sklearn.model_selection import train_test_split, KFold

project_root = Path(__file__).resolve().parents[1]
processed_dir = project_root / "data" / "processed"

SEED = 42


def create_splits(dataset):
    folder = processed_dir / dataset

    with np.load(folder / "features.npz") as data:
        n_queries = len(data["X"])

    all_indices = np.arange(n_queries)

    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=0.20,
        random_state=SEED,
        shuffle=True,
    )

    train_indices = np.sort(train_indices)
    test_indices = np.sort(test_indices)

    # Check that the two pools are separate and cover every query.
    assert set(train_indices).isdisjoint(test_indices)
    assert set(train_indices) | set(test_indices) == set(all_indices)

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    folds = []
    validation_indices_seen = []

    print(f"\n{dataset}:")
    print("Training pool:", len(train_indices))
    print("Held-out test queries:", len(test_indices))

    for fold_number, (fit_positions, val_positions) in enumerate(
        kfold.split(train_indices), start=1
    ):
        # KFold returns positions within the training pool.
        # Convert them to row indices in the full X and y arrays.
        fit_indices = np.sort(train_indices[fit_positions])
        val_indices = np.sort(train_indices[val_positions])

        assert set(fit_indices).isdisjoint(val_indices)
        assert set(fit_indices).isdisjoint(test_indices)
        assert set(val_indices).isdisjoint(test_indices)
        assert (
            set(fit_indices) | set(val_indices)
            == set(train_indices)
        )

        validation_indices_seen.extend(val_indices.tolist())

        folds.append({
            "fold": fold_number,
            "fit_indices": fit_indices.tolist(),
            "validation_indices": val_indices.tolist(),
        })

        print(
            f"Fold {fold_number}: "
            f"{len(fit_indices)} fit, "
            f"{len(val_indices)} validation"
        )

    # Every training-pool query must be used for validation exactly once.
    assert sorted(validation_indices_seen) == train_indices.tolist()

    splits = {
        "seed": SEED,
        "test_fraction": 0.20,
        "index_description": "Row indices in features.npz and query_rows.csv",
        "train_indices": train_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "cv_folds": folds,
    }

    with (folder / "splits.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(splits, file, indent=2)

    print("All split checks passed.")
    print("Saved:", folder / "splits.json")


if __name__ == "__main__":
    create_splits("hinton")
    create_splits("alyawarra")