"""Final-model inference: ask a trained network for a person's relatives.

  python src/predict_nn.py hinton Alfonso uncle
  python src/predict_nn.py alyawarra Person12 Term5 --top 8
Uses models/nn_<dataset>.pt, written by `nn_experiments.py test <dataset>`.
"""
import argparse, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nn_data import ROOT
from nn_models import FiveLayer, scores


def predict(dataset, person, relation, top=5):
    ck = torch.load(ROOT / "models" / f"nn_{dataset}.pt")
    people, relations = ck["people"], ck["relations"]
    if person not in people or relation not in relations:
        raise SystemExit(f"Unknown person or relation. People: {people[:5]}...  Relations: {relations}")
    m = FiveLayer(len(people), len(relations), ck["width"])
    m.load_state_dict(ck["state_dict"])
    s = scores(m, [people.index(person)], [relations.index(relation)])[0]
    order = s.argsort()[::-1][:top]
    return [(people[i], float(s[i]), bool(s[i] >= ck["threshold"])) for i in order], ck["threshold"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["hinton", "alyawarra"])
    ap.add_argument("person"); ap.add_argument("relation")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    ranked, thr = predict(a.dataset, a.person, a.relation, a.top)
    print(f"Who is {a.person}'s {a.relation}?  (predicted set = score >= {thr:.2f})")
    for name, score, yes in ranked:
        print(f"  {name:<14} {score:.3f}  {'<- predicted' if yes else ''}")
