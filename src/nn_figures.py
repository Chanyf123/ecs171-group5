"""Result figures and the per-term analysis for the neural-network experiments.

  python src/nn_figures.py     (after nn_experiments.py)
  -> results/figures/nn_*.(png|pdf), results/nn/per_term_alyawarra.json
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nn_data import SharedData, ENGLISH, GENERATION, ROOT
from nn_models import FiveLayer, scores
from metrics import filtered_hits_at_k
from plot_style import plt, save, BLUE, ORANGE, PURPLE, GREY, COL_W

RES = ROOT / "results" / "nn"
load = lambda n: json.loads((RES / n).read_text())


def width_l2(dataset):
    rows = load(f"sweep_{dataset}.json")
    test = load(f"test_{dataset}.json")
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    for l2, c, m, lab in [(0.0, GREY, "s", "L2 = 0"), (1e-4, BLUE, "o", "L2 = 1e-4"), (1e-3, ORANGE, "^", "L2 = 1e-3")]:
        r = sorted([x for x in rows if x["l2"] == l2], key=lambda x: x["width"])
        ax.errorbar([x["width"] for x in r], [x["cv_hits_at_1_mean"] for x in r],
                    yerr=[x["cv_hits_at_1_std"] for x in r], color=c, marker=m, ms=4, capsize=2, lw=1.4, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks([12, 24, 48, 96, 192], ["12", "24", "48", "96", "192"])
    ax.set_xlabel("hidden width (central layer; 12 = paper)")
    ax.set_ylabel("CV top-1 accuracy")
    top = max(x["cv_hits_at_1_mean"] + x["cv_hits_at_1_std"] for x in rows)
    ax.set_ylim(0, top * 1.3)
    ax.legend(loc="upper left", ncol=3)
    save(fig, f"nn_width_l2_{dataset}")


def seeds():
    s = load("seed_study.json")["hinton"]
    widths = [6, 12, 24, 48, 96]
    x = np.arange(len(widths))
    fig, ax = plt.subplots(figsize=(COL_W, 1.7))
    a = [s[f"adam_w{w}"]["fit"] for w in widths]
    g = [s[f"sgd_w{w}"]["fit"] for w in widths]
    ax.bar(x - 0.19, a, 0.36, color=BLUE, label="Adam")
    ax.bar(x + 0.19, g, 0.36, color=ORANGE, label="SGD + momentum (paper's optimizer)")
    for i in range(len(widths)):
        ax.text(i - 0.19, a[i] + 0.4, str(a[i]), ha="center", fontsize=6.5)
        ax.text(i + 0.19, g[i] + 0.4, str(g[i]), ha="center", fontsize=6.5)
    ax.set_xticks(x, [str(w) for w in widths])
    ax.set_xlabel("hidden width (12 = paper)")
    ax.set_ylabel("runs that fit (of 20)")
    ax.set_ylim(0, 29)
    ax.legend(loc="upper left")
    save(fig, "nn_seeds")


def probes():
    p = load("probes_hinton.json")
    attrs = ["nationality", "generation", "gender"]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(COL_W, 1.7))
    un = [np.mean([p["w12_untrained"][a], p["w48_untrained"][a]]) for a in attrs]
    for off, vals, c, lab in [(-0.25, [p["w12_trained"][a] for a in attrs], BLUE, "trained, width 12"),
                              (0.0, [p["w48_trained"][a] for a in attrs], PURPLE, "trained, width 48"),
                              (0.25, un, ORANGE, "untrained (control)")]:
        ax.bar(x + off, vals, 0.23, color=c, label=lab)
    ax.axhline(0.5, color=GREY, lw=0.8, ls="--")
    ax.text(2.45, 0.53, "chance", fontsize=6.5, color="#5A6070", ha="right",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_xticks(x, attrs)
    ax.set_ylabel("probe accuracy")
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right")
    save(fig, "nn_probes")


def pca():
    ck = torch.load(ROOT / "models" / "nn_hinton_all_facts.pt")
    people = ck["people"]
    m = FiveLayer(len(people), len(ck["relations"]), ck["width"])
    m.load_state_dict(ck["state_dict"])
    with torch.no_grad():
        H = m.person_code(torch.arange(len(people))).numpy()
    p = PCA(2)
    Z = p.fit_transform(H)
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    marks = {0: ("o", "grandparents"), 1: ("s", "parents / in-laws"), 2: ("^", "grandchildren")}
    for nat, c in [(True, BLUE), (False, ORANGE)]:
        for g, (mk, lab) in marks.items():
            idx = [i for i, n in enumerate(people) if (n in ENGLISH) == nat and GENERATION.get(n, 1) == g]
            ax.scatter(Z[idx, 0], Z[idx, 1], c=c, marker=mk, s=28, edgecolor="white", linewidth=0.6,
                       label=f"{'English' if nat else 'Italian'}, {lab}")
    ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]:.0%})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=6.5)
    save(fig, "nn_pca")
    # how well each PC separates the attributes (for the write-up)
    nat = np.array([n in ENGLISH for n in people])
    gen = np.array([GENERATION.get(n, 1) for n in people])
    out = {"explained_variance": [float(v) for v in p.explained_variance_ratio_]}
    for k in range(2):
        out[f"pc{k + 1}_corr_nationality"] = float(np.corrcoef(Z[:, k], nat)[0, 1])
        out[f"pc{k + 1}_corr_generation"] = float(np.corrcoef(Z[:, k], gen)[0, 1])
    (RES / "pca_hinton.json").write_text(json.dumps(out, indent=2))
    print("PCA", out)


def per_term():
    d = SharedData("alyawarra")
    ck = torch.load(ROOT / "models" / "nn_alyawarra.pt")
    m = FiveLayer(d.n_people, d.n_rel, ck["width"])
    m.load_state_dict(ck["state_dict"])
    out = {}
    for r, name in enumerate(d.relations):
        idx = d.test[d.R[d.test] == r]
        if len(idx) == 0:
            continue
        S = scores(m, *d.inputs(idx))
        out[name] = {"hits_at_1": filtered_hits_at_k(d.y[idx], S, 1), "hits_at_3": filtered_hits_at_k(d.y[idx], S, 3),
                     "test_queries": int(len(idx)),
                     "train_facts": int(d.y[d.train][d.R[d.train] == r].sum())}
    (RES / "per_term_alyawarra.json").write_text(json.dumps(out, indent=2))
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    ax.scatter([v["train_facts"] for v in out.values()], [v["hits_at_1"] for v in out.values()],
               s=[8 + 3 * v["test_queries"] for v in out.values()], color=BLUE, alpha=0.85, edgecolor="white", lw=0.5)
    for k, v in out.items():
        if v["hits_at_1"] < 0.15:
            ax.annotate(k.replace("Term", "T"), (v["train_facts"], v["hits_at_1"]), xytext=(3, 2),
                        textcoords="offset points", fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("training facts for the term (log scale)")
    ax.set_ylabel("test top-1 accuracy")
    ax.set_ylim(-0.03, 1.03)
    save(fig, "nn_per_term")
    for k, v in sorted(out.items(), key=lambda kv: -kv[1]["train_facts"]):
        print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})


if __name__ == "__main__":
    parts = sys.argv[1:] or ["width_l2", "seeds", "probes", "pca", "per_term"]
    for p in parts:
        if p == "width_l2":
            width_l2("alyawarra"); width_l2("hinton")
        else:
            globals()[p]()
