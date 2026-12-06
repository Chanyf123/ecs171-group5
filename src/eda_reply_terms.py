"""EDA: does the term A uses for B decide the term B uses back for A?

  python src/eda_reply_terms.py   -> results/figures/alyawarra_reply_terms.(png|pdf), results/eda_reply_terms.json
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import plt, save, COL_W

ROOT = Path(__file__).resolve().parents[1]
facts = pd.read_csv(ROOT / "data" / "processed" / "alyawarra_facts.csv")
term_of = {(a, b): r for a, r, b in facts[["person", "relation", "answer"]].itertuples(index=False)}

reply = defaultdict(Counter)
for (a, b), r in term_of.items():
    if (b, a) in term_of:
        reply[r][term_of[(b, a)]] += 1

top_share = {t: c.most_common(1)[0][1] / sum(c.values()) for t, c in reply.items()}
summary = {"facts": len(term_of), "facts_with_reply": int(sum(sum(c.values()) for c in reply.values())),
           "mean_top_reply_share": float(np.mean(list(top_share.values()))),
           "top_reply_share_per_term": top_share}
(ROOT / "results" / "eda_reply_terms.json").write_text(json.dumps(summary, indent=2))
print({k: v for k, v in summary.items() if k != "top_reply_share_per_term"})

counts = facts["relation"].value_counts()
keep = sorted([t for t, c in counts.items() if c >= 50], key=lambda t: int(t[4:]))
M = np.array([[reply[t][u] for u in keep] for t in keep], dtype=float)
M = M / np.maximum(M.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(COL_W, 3.0))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
labels = [t.replace("Term", "T") for t in keep]
ax.set_xticks(range(len(keep)), labels, rotation=90)
ax.set_yticks(range(len(keep)), labels)
ax.set_xlabel("term B uses back for A")
ax.set_ylabel("term A uses for B")
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("share of replies", fontsize=7)
save(fig, "alyawarra_reply_terms")
