import numpy as np
from metrics import evaluate_scores

# Three possible people: A, B and C.
# A and C are correct; the model predicts A and B at threshold 0.5.
y_true = np.array([[1, 0, 1]])
scores = np.array([[0.9, 0.8, 0.2]])

results = evaluate_scores(y_true, scores, threshold=0.5)

expected = {
    "filtered_hits_at_1": 0.5,
    "filtered_hits_at_3": 1.0,
    "query_precision": 0.5,
    "query_recall": 0.5,
    "query_f1": 0.5,
}

for name, value in results.items():
    print(f"{name}: {value:.4f}")
    assert np.isclose(value, expected[name]), name

print("All example checks passed.")