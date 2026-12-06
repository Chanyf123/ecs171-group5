"""Neural-network experiments on the shared splits, scored with the shared metrics.

  python src/nn_experiments.py sweep alyawarra   # RQ2: 5-fold CV over width x L2
  python src/nn_experiments.py test alyawarra    # 3-model comparison on the test split (run once)
  python src/nn_experiments.py sweep hinton
  python src/nn_experiments.py test hinton
  python src/nn_experiments.py replication       # the paper's own 100/4 split, 20 repeats
  python src/nn_experiments.py seeds             # RQ3: how often training fits, across 20 seeds
  python src/nn_experiments.py probes            # RQ1: linear probes on learned person codes
Outputs go to results/nn/.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nn_data import SharedData, hinton_attributes, ROOT
from nn_models import FiveLayer, train, scores, fits_training_set
from metrics import evaluate_scores, answer_set_metrics, filtered_hits_at_k
from baseline_logistic import predict_logistic_scores

torch.set_num_threads(1)
OUT = ROOT / "results" / "nn"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "models"
WIDTHS = [12, 24, 48, 96, 192]          # 12 = the paper's network
L2S = [0.0, 1e-4, 1e-3]
THRESHOLDS = np.linspace(0.05, 0.95, 19)


def fit(d, idx, width, l2, seed, **kw):
    torch.manual_seed(seed)
    m = FiveLayer(d.n_people, d.n_rel, width)
    loss = train(m, *d.inputs(idx), d.y[idx], l2=l2, **kw)
    return m, loss


def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2))
    print("wrote results/nn/" + name + ".json", flush=True)


def best_threshold(Y, S):
    return float(max(THRESHOLDS, key=lambda t: (answer_set_metrics(Y, S, float(t))["query_f1"], -abs(t - 0.5))))


# ----------------------------------------------------------------- RQ2: CV sweep
def sweep(dataset):
    d = SharedData(dataset)
    rows = []
    for w in WIDTHS:
        for l2 in L2S:
            t = time.time()
            pooled = np.full(d.y.shape, np.nan, dtype=np.float32)
            fold_h1 = []
            for k, (fi, vi) in enumerate(d.folds):
                m, _ = fit(d, fi, w, l2, seed=k)
                S = scores(m, *d.inputs(vi))
                pooled[vi] = S
                fold_h1.append(filtered_hits_at_k(d.y[vi], S, 1))
            Yt, St = d.y[d.train], pooled[d.train]
            thr = best_threshold(Yt, St)
            row = {"width": w, "l2": l2, "cv_hits_at_1_mean": float(np.mean(fold_h1)),
                   "cv_hits_at_1_std": float(np.std(fold_h1)), "threshold": thr,
                   **{f"pooled_{k}": v for k, v in evaluate_scores(Yt, St, thr).items()}}
            rows.append(row)
            print(dataset, w, l2, round(row["cv_hits_at_1_mean"], 3), f"{time.time() - t:.0f}s", flush=True)
    save(f"sweep_{dataset}", rows)


# ------------------------------------------- 3-model comparison on the test split
def test(dataset):
    d = SharedData(dataset)
    rows = json.loads((OUT / f"sweep_{dataset}.json").read_text())
    pick = lambda rs: max(rs, key=lambda r: r["cv_hits_at_1_mean"])
    paper = pick([r for r in rows if r["width"] == 12])
    wide = pick(rows)
    logi = json.loads((ROOT / "results" / "logistic_tuning" / dataset / "selected_configuration.json").read_text())
    logi = logi["selected_configuration"]
    out = {}
    # 1) logistic baseline: the team's tuned configuration (deterministic, so one run)
    S = predict_logistic_scores(d.X[d.train], d.y[d.train], d.X[d.test], C=logi["C"])
    out["logistic"] = {"config": {"C": logi["C"], "threshold": logi["threshold"]},
                       "runs": [evaluate_scores(d.y[d.test], S, logi["threshold"])]}
    # 2) paper's network and 3) best wider network: 5 seeds each
    for name, cfg in [("paper_net", paper), ("wide_net", wide)]:
        runs = []
        for seed in range(5):
            m, loss = fit(d, d.train, cfg["width"], cfg["l2"], seed)
            S = scores(m, *d.inputs(d.test))
            runs.append({**evaluate_scores(d.y[d.test], S, cfg["threshold"]), "train_loss": loss})
            if name == "wide_net" and seed == 0:
                MODELS.mkdir(exist_ok=True)
                torch.save({"state_dict": m.state_dict(), "width": cfg["width"], "threshold": cfg["threshold"],
                            "people": d.people, "relations": d.relations}, MODELS / f"nn_{dataset}.pt")
        out[name] = {"config": {"width": cfg["width"], "l2": cfg["l2"], "threshold": cfg["threshold"]}, "runs": runs}
    for name, v in out.items():
        v["mean"] = {k: float(np.mean([r[k] for r in v["runs"]])) for k in v["runs"][0]}
        v["std"] = {k: float(np.std([r[k] for r in v["runs"]])) for k in v["runs"][0]}
        print(dataset, name, v["config"], {k: round(x, 3) for k, x in v["mean"].items()}, flush=True)
    save(f"test_{dataset}", out)


# ------------------------------------ the paper's own setup: 100 train / 4 test
def replication():
    d = SharedData("hinton")
    out = {}
    for name, w in [("paper_net", 12), ("wide_net", 48)]:
        correct = total = 0
        for seed in range(20):
            idx = np.random.default_rng(seed).permutation(len(d.y))
            te, tr = idx[:4], idx[4:]
            m, _ = fit(d, tr, w, 0.0, seed)
            S = scores(m, *d.inputs(te))
            correct += int(sum(d.y[i, s.argmax()] == 1 for s, i in zip(S, te)))
            total += 4
        out[name] = {"width": w, "test_correct": correct, "test_total": total}
    correct = total = 0
    for seed in range(20):
        idx = np.random.default_rng(seed).permutation(len(d.y))
        te, tr = idx[:4], idx[4:]
        S = predict_logistic_scores(d.X[tr], d.y[tr], d.X[te], C=10.0)
        correct += int(sum(d.y[i, s.argmax()] == 1 for s, i in zip(S, te)))
        total += 4
    out["logistic"] = {"C": 10.0, "test_correct": correct, "test_total": total}
    print(out, flush=True)
    save("replication_hinton", out)


# ------------------------------------------------- RQ3: reliability across seeds
def seeds():
    d = SharedData("hinton")
    allq = np.arange(len(d.y))
    out = {"hinton": {}, "alyawarra": {}}
    for opt in ["sgd", "adam"]:
        for w in [6, 12, 24, 48, 96]:
            fitted, losses = 0, []
            for s in range(20):
                m, loss = fit(d, allq, w, 0.0, s, optimizer=opt)
                fitted += fits_training_set(scores(m, *d.inputs(allq)), d.y)
                losses.append(loss)
                if opt == "adam" and w == 48 and s == 0:
                    torch.save({"state_dict": m.state_dict(), "width": 48, "people": d.people,
                                "relations": d.relations}, MODELS / "nn_hinton_all_facts.pt")
            out["hinton"][f"{opt}_w{w}"] = {"fit": fitted, "of": 20, "loss_median": float(np.median(losses))}
            print("hinton", opt, w, out["hinton"][f"{opt}_w{w}"], flush=True)
    fitted = 0
    for s in range(20):
        m, _ = fit(d, allq, 12, 0.0, s, epochs=10000)
        fitted += fits_training_set(scores(m, *d.inputs(allq)), d.y)
    out["hinton"]["adam_w12_10000_epochs"] = {"fit": fitted, "of": 20}
    print("hinton w12 long", fitted, flush=True)
    a = SharedData("alyawarra")
    for w in [12, 48, 192]:
        losses = [fit(a, a.train, w, 0.0, s)[1] for s in range(20)]
        out["alyawarra"][f"adam_w{w}"] = {"loss_mean": float(np.mean(losses)), "loss_std": float(np.std(losses))}
        print("alyawarra", w, out["alyawarra"][f"adam_w{w}"], flush=True)
    save("seed_study", out)


# ------------------------------------------- RQ1: linear probes on person codes
def probes():
    d = SharedData("hinton")
    allq = np.arange(len(d.y))
    attrs = hinton_attributes(d.people)
    persons = torch.arange(d.n_people)
    out = {"chance": {a: float(np.bincount(y).max() / len(y)) for a, y in attrs.items()}}
    for w in [12, 48]:
        for trained in [True, False]:
            accs = {a: [] for a in attrs}
            for s in range(20):
                if trained:   # width 12 is slow to fit (see seed study), so it gets a longer budget
                    m, _ = fit(d, allq, w, 0.0, s, epochs=10000 if w == 12 else 3000)
                else:
                    torch.manual_seed(s); m = FiveLayer(d.n_people, d.n_rel, w)
                with torch.no_grad():
                    H = m.person_code(persons).numpy()
                for a, y in attrs.items():
                    cv = StratifiedKFold(4, shuffle=True, random_state=s)
                    accs[a].append(cross_val_score(LogisticRegression(C=10.0, max_iter=2000), H, y, cv=cv).mean())
            key = f"w{w}_{'trained' if trained else 'untrained'}"
            out[key] = {a: float(np.mean(v)) for a, v in accs.items()}
            print(key, out[key], flush=True)
    save("probes_hinton", out)


if __name__ == "__main__":
    part = sys.argv[1]
    globals()[part](*sys.argv[2:])
