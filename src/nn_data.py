"""Loads the team's shared processed data (features, splits, mappings) for the
neural-network experiments, so every model uses the same queries and splits."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class SharedData:
    """One dataset: X (one-hot person + relation), y (multi-hot answers), splits, names."""

    def __init__(self, dataset):
        folder = ROOT / "data" / "processed" / dataset
        with np.load(folder / "features.npz") as f:
            self.X, self.y = f["X"].astype(np.float32), f["y"].astype(np.float32)
        self.splits = json.loads((folder / "splits.json").read_text())
        m = json.loads((folder / "mappings.json").read_text())
        self.people, self.relations = m["people"], m["relations"]
        self.n_people, self.n_rel = len(self.people), len(self.relations)
        # index form of the one-hot inputs
        self.P = self.X[:, : self.n_people].argmax(1)
        self.R = self.X[:, self.n_people:].argmax(1)
        self.train = np.array(self.splits["train_indices"])
        self.test = np.array(self.splits["test_indices"])
        self.folds = [(np.array(f["fit_indices"]), np.array(f["validation_indices"])) for f in self.splits["cv_folds"]]
        self.name = dataset

    def inputs(self, idx):
        return self.P[idx], self.R[idx]


# Person attributes for the family trees, read off Fig. 2 of Rumelhart et al. (1986).
# Used ONLY to train linear probes on the learned codes, never for training the networks.
ENGLISH = {"Christopher", "Penelope", "Andrew", "Christine", "Margaret", "Arthur",
           "Victoria", "James", "Jennifer", "Charles", "Colin", "Charlotte"}
MALE = {"Christopher", "Andrew", "Arthur", "James", "Charles", "Colin",
        "Roberto", "Pierro", "Emilio", "Marco", "Tomaso", "Alfonso"}
GENERATION = {**{p: 0 for p in ["Christopher", "Penelope", "Andrew", "Christine",
                                "Roberto", "Maria", "Pierro", "Francesca"]},
              **{p: 2 for p in ["Colin", "Charlotte", "Alfonso", "Sophia"]}}


def hinton_attributes(people):
    return {
        "nationality": np.array([0 if p in ENGLISH else 1 for p in people]),
        "gender": np.array([1 if p in MALE else 0 for p in people]),
        "generation": np.array([GENERATION.get(p, 1) for p in people]),
    }
