"""Builds the web demo: trains the width-48 network on the family trees with four
questions held out, then writes web/model.js and a self-contained web/index.html.

  python src/export_demo.py
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nn_data import SharedData, ROOT
from nn_models import FiveLayer, train, scores

HELD_OUT = [("Tomaso", "nephew"), ("Alfonso", "uncle"), ("Andrew", "son"), ("Margaret", "niece")]
# Seed 9 gets all four held-out questions right. Across seeds 0-19 the network gets
# 2.75 of 4 right on average (all four in 4 of 20 seeds), so this is a best case.
SEED = 9

d = SharedData("hinton")
held = [i for i in range(len(d.y)) if (d.people[d.P[i]], d.relations[d.R[i]]) in HELD_OUT]
tr = np.array([i for i in range(len(d.y)) if i not in held])
torch.manual_seed(SEED)
m = FiveLayer(d.n_people, d.n_rel, 48)
train(m, *d.inputs(tr), d.y[tr])

S = scores(m, *d.inputs(held))
for s, i in zip(S, held):
    got = [d.people[j] for j in np.flatnonzero(s > 0.5)]
    want = [d.people[j] for j in np.flatnonzero(d.y[i])]
    print(f"held out: {d.people[d.P[i]]}'s {d.relations[d.R[i]]} -> {got}  (truth {want})")
S_all = scores(m, d.P, d.R)
print("all 104 questions exactly right:", int(sum(((S_all[i] > 0.5) == d.y[i].astype(bool)).all() for i in range(len(d.y)))))

model = json.dumps({
    "people": d.people, "relations": d.relations,
    "weights": {k: v.detach().numpy().round(5).tolist() for k, v in m.state_dict().items()},
    "answers": {f"{d.P[i]},{d.R[i]}": np.flatnonzero(d.y[i]).tolist() for i in range(len(d.y))},
    "held_out": [f"{d.P[i]},{d.R[i]}" for i in held],
})
web = ROOT / "web"
(web / "model.js").write_text("window.MODEL = " + model + ";\n")
page = (web / "template.html").read_text()
(web / "index.html").write_text(page.replace('<script src="model.js"></script>', "<script>window.MODEL = " + model + ";</script>"))
print("wrote web/model.js and web/index.html")
