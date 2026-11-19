import numpy as np


def check_inputs(y_true, scores):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)

    if y_true.ndim != 2 or y_true.shape != scores.shape:
        raise ValueError("Targets and scores must have the same 2D shape.")

    if y_true.shape[0] == 0 or y_true.shape[1] == 0:
        raise ValueError("Inputs must not be empty.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Targets must contain only 0 and 1.")

    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")

    if np.any(y_true.sum(axis=1) == 0):
        raise ValueError("Each query must have a recorded correct answer.")

    return y_true.astype(bool), scores


def filtered_hits_at_k(y_true, scores, k):
    y_true, scores = check_inputs(y_true, scores)

    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    hits = []

    for correct, query_scores in zip(y_true, scores):
        correct_indices = np.flatnonzero(correct)

        for answer_index in correct_indices:
            # Keep this correct answer and all incorrect candidates.
            candidates = np.flatnonzero(~correct)
            candidates = np.append(candidates, answer_index)
            candidates = np.sort(candidates)

            # Higher scores rank first.
            # Equal scores use ascending person-column index.
            order = np.argsort(
                -query_scores[candidates],
                kind="stable",
            )
            ranked_candidates = candidates[order]

            rank = np.flatnonzero(
                ranked_candidates == answer_index
            )[0] + 1

            hits.append(rank <= k)

    # Each recorded correct answer contributes equally.
    return float(np.mean(hits))


def answer_set_metrics(y_true, scores, threshold=0.5):
    y_true, scores = check_inputs(y_true, scores)
    predicted = scores >= threshold

    true_positives = (predicted & y_true).sum(axis=1)
    predicted_count = predicted.sum(axis=1)
    correct_count = y_true.sum(axis=1)

    precision = np.divide(
        true_positives,
        predicted_count,
        out=np.zeros(len(y_true), dtype=float),
        where=predicted_count > 0,
    )

    recall = true_positives / correct_count

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(y_true), dtype=float),
        where=(precision + recall) > 0,
    )

    return {
        "query_precision": float(precision.mean()),
        "query_recall": float(recall.mean()),
        "query_f1": float(f1.mean()),
    }


def evaluate_scores(y_true, scores, threshold=0.5):
    return {
        "filtered_hits_at_1": filtered_hits_at_k(y_true, scores, 1),
        "filtered_hits_at_3": filtered_hits_at_k(y_true, scores, 3),
        **answer_set_metrics(y_true, scores, threshold),
    }