from pathlib import Path
import json
import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
processed_dir = project_root / "data" / "processed"


def prepare_dataset(dataset):
    facts = pd.read_csv(processed_dir / f"{dataset}_facts.csv")

    # Sort names and IDs consistently so all teammates use the same order.
    if dataset == "alyawarra":
        people = sorted(
            set(facts["person"]) | set(facts["answer"]),
            key=lambda name: int(name.removeprefix("Person")),
        )
        relations = sorted(
            facts["relation"].unique(),
            key=lambda name: int(name.removeprefix("Term")),
        )
    else:
        people = sorted(set(facts["person"]) | set(facts["answer"]))
        relations = sorted(facts["relation"].unique())

    person_to_index = {
        person: index for index, person in enumerate(people)
    }
    relation_to_index = {
        relation: index for index, relation in enumerate(relations)
    }

    # One row per observed query, keeping all its answers together.
    grouped = (
        facts.groupby(["person", "relation"])["answer"]
        .agg(lambda answers: sorted(set(answers)))
        .reset_index(name="answers")
    )

    # Order queries by the saved person and relation indices.
    grouped["person_index"] = grouped["person"].map(person_to_index)
    grouped["relation_index"] = grouped["relation"].map(relation_to_index)
    grouped = grouped.sort_values(
        ["person_index", "relation_index"]
    ).reset_index(drop=True)

    n_queries = len(grouped)
    n_people = len(people)
    n_relations = len(relations)

    X = np.zeros(
        (n_queries, n_people + n_relations),
        dtype=np.float32,
    )
    y = np.zeros((n_queries, n_people), dtype=np.float32)

    for row_index, row in grouped.iterrows():
        X[row_index, row["person_index"]] = 1
        X[row_index, n_people + row["relation_index"]] = 1

        for answer in row["answers"]:
            y[row_index, person_to_index[answer]] = 1

    # Check that encoding preserved the facts and query structure.
    assert np.all(X.sum(axis=1) == 2)
    assert np.all(y.sum(axis=1) >= 1)
    assert int(y.sum()) == len(facts)

    output_dir = processed_dir / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(output_dir / "features.npz", X=X, y=y)

    mappings = {
        "people": people,
        "relations": relations,
        "person_to_index": person_to_index,
        "relation_to_index": relation_to_index,
    }

    with (output_dir / "mappings.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(mappings, file, indent=2)

    # Save the query corresponding to each array row.
    query_rows = grouped[["person", "relation"]].copy()
    query_rows.insert(0, "query_index", np.arange(n_queries))
    query_rows["answer_count"] = y.sum(axis=1).astype(int)
    query_rows.to_csv(output_dir / "query_rows.csv", index=False)

    print(f"\n{dataset}:")
    print("Input shape:", X.shape)
    print("Target shape:", y.shape)
    print("Total positive target entries:", int(y.sum()))
    print("Saved to:", output_dir)


if __name__ == "__main__":
    prepare_dataset("hinton")
    prepare_dataset("alyawarra")