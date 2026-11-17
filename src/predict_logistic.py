from pathlib import Path
import argparse
import json

import joblib
import numpy as np

project_root = Path(__file__).resolve().parents[1]


def predict_relatives(bundle, person, relation, top_k=5):
    mappings = bundle["mappings"]
    people = mappings["people"]
    relations = mappings["relations"]

    if person not in mappings["person_to_index"]:
        raise ValueError(f"Unknown person: {person}")

    if relation not in mappings["relation_to_index"]:
        raise ValueError(f"Unknown relation: {relation}")

    # Apply the same encoding used during training.
    X = np.zeros((1, len(people) + len(relations)), dtype=np.float32)

    person_index = mappings["person_to_index"][person]
    relation_index = mappings["relation_to_index"][relation]

    X[0, person_index] = 1
    X[0, len(people) + relation_index] = 1

    scores = np.zeros(len(people), dtype=float)

    for index, classifier in enumerate(bundle["classifiers"]):
        if isinstance(classifier, (float, int)):
            scores[index] = classifier
        else:
            positive_column = np.flatnonzero(
                classifier.classes_ == 1
            )[0]

            scores[index] = classifier.predict_proba(X)[
                0, positive_column
            ]

    # Match the ranking tie rule used by our metrics.
    ranking = np.argsort(-scores, kind="stable")
    threshold = bundle["threshold"]

    def candidate(index):
        return {
            "person": people[index],
            "score": float(scores[index]),
        }

    return {
        "dataset": bundle["dataset"],
        "person": person,
        "relation": relation,
        "threshold": threshold,
        "predicted_answers": [
            candidate(index)
            for index in ranking
            if scores[index] >= threshold
        ],
        "top_candidates": [
            candidate(index)
            for index in ranking[:top_k]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["hinton", "alyawarra"],
        required=True,
    )
    parser.add_argument("--person", required=True)
    parser.add_argument("--relation", required=True)
    args = parser.parse_args()

    model_path = (
        project_root / "models" / f"{args.dataset}_logistic.joblib"
    )
    bundle = joblib.load(model_path)

    result = predict_relatives(
        bundle,
        args.person,
        args.relation,
    )

    print(json.dumps(result, indent=2))