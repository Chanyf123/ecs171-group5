# Do back-prop networks really learn kinship?

ECS 171 · Group 5 · Kara Rei de Lange, Chan Yi Feng, Ashwin Govind

This project is inspired by Rumelhart, Hinton & Williams (1986), *Learning representations by back-propagating errors*, Nature 323, 533–536. The paper trained a small network on 104 family-tree facts. By inspecting its weights, the authors showed that hidden units learn features such as nationality and generation. They also reported that networks rarely get stuck in poor local minima. We test both claims quantitatively, on the paper's family trees and on a real kinship dataset about 100 times larger.

- **RQ1:** Can linear probes recover person attributes (nationality, generation, gender) from the hidden units?
- **RQ2:** How do hidden width and L2 penalty affect accuracy on held-out queries?
- **RQ3:** Across 20 random seeds, how reliably does training succeed, and does width help?

**Web demo:** [LINK TO GITHUB PAGES DEMO]. The same page is `web/index.html`, which opens offline with a double-click.

## Results

All numbers are on the shared test split (`splits.json`, used once), as the mean ± std over 5 seeds for the networks. The logistic baseline is deterministic.

| Model (selected by 5-fold CV) | Alyawarra top-1 | top-3 | F1 | Family trees top-1 | top-3 | F1 |
|---|---|---|---|---|---|---|
| Logistic regression, no hidden layer | 0.0% | 0.6% | 0.15 | 0.0% | 13.0% | 0.14 |
| Paper's 5-layer network (width 12, L2 1e-4) | 5.1 ± 1.0% | 11.4 ± 1.5% | 0.17 | 16.5 ± 10.4% | 47.0 ± 10.1% | 0.26 |
| Wider network (Alyawarra: width 96; family: width 192; L2 1e-4) | **51.4 ± 2.3%** | **69.2 ± 3.4%** | **0.60** | **64.3 ± 17.5%** | **80.0 ± 9.4%** | **0.61** |

- **RQ2, width and L2:** CV accuracy rises steeply from width 12 to 48 and levels off after that. A small L2 penalty (1e-4) is best at every width: no L2 overfits (20–23%), and 1e-3 underfits.
- **RQ1, probes:** nationality and generation are linearly readable from the learned person codes (84–100% and 82–84%), against about 50% for untrained networks. Gender is below chance (24–37%): the relation already fixes the answer's gender, so the network has no reason to encode it.
- **RQ3, reliability:** within 3,000 epochs, the share of 20 seeds that fit all 104 family-tree facts is 0, 0, 9, 20 and 20 for widths 6, 12, 24, 48 and 96. Width 12 fits in 9 of 20 seeds with 10,000 epochs. The paper's optimizer, gradient descent with momentum, fit 0 of 100 runs. Almost all of those runs stayed on a plateau where they predict nobody. On Alyawarra, the final training loss across 20 seeds falls from 14.2 ± 1.3 (width 12) to 2.3 ± 0.3 (width 48) and 0.30 ± 0.09 (width 192).
- **The paper's own split** (100 train / 4 test, 20 random repeats): logistic 0/80, width 12 8/80, width 48 37/80 test questions answered correctly.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## Reproduce everything

Run from the repository root, in this order. Every script writes into `data/processed/`, `results/` or `models/`.

| Step | Command | What it does |
|---|---|---|
| 1. Data inspection and cleaning | `python src/inspect_hinton.py`<br>`python src/inspect_alyawarra.py` | Parses the raw files, checks for invalid lines and duplicates, writes `data/processed/*_facts.csv` and `*_queries.csv` |
| 2. Exploratory data analysis | `python src/eda_hinton.py`<br>`python src/eda_alyawarra.py`<br>`python src/eda_reply_terms.py` | Relation and term counts, answers per query, reply-term matrix (`results/figures/`) |
| 3. Feature engineering | `python src/prepare_features.py` | One-hot person + one-hot relation inputs, multi-hot targets (`features.npz`, `mappings.json`) |
| 4. Shared splits | `python src/create_splits.py` | Query-level 80/20 train/test split and 5 CV folds, seed 42 (`splits.json`) |
| 5. Metrics | `python src/check_metrics.py` | Sanity checks for filtered top-k accuracy (Hits@k) and per-query precision/recall/F1 (`src/metrics.py`) |
| 6. Baseline training and tuning | `python src/validate_logistic.py`<br>`python src/tune_logistic.py` | Logistic regression (no hidden layer), C and threshold tuned by 5-fold CV |
| 7. Neural network tuning (RQ2) | `python src/nn_experiments.py sweep alyawarra`<br>`python src/nn_experiments.py sweep hinton` | Paper's 5-layer network, 5-fold CV over width × L2 |
| 8. Model evaluation and comparison | `python src/nn_experiments.py test alyawarra`<br>`python src/nn_experiments.py test hinton`<br>`python src/nn_experiments.py replication` | Baseline vs paper's network vs best wider network on the held-out test split (used once); the paper's own 100/4 split |
| 9. Analysis (RQ1, RQ3) | `python src/nn_experiments.py probes`<br>`python src/nn_experiments.py seeds` | Linear probes on learned person codes; 20-seed reliability study |
| 10. Figures | `python src/nn_figures.py` | Width × L2 curves, seeds, probes, PCA, per-term accuracy (`results/figures/nn_*`) |
| 11. Final model inference | `python src/predict_nn.py hinton Alfonso uncle`<br>`python src/save_logistic.py` + `python src/predict_logistic.py` | Ranks every person for a (person, relation) question |
| 12. Web demo | `python src/export_demo.py` | Trains the demo network and writes `web/index.html` (self-contained) and `web/model.js` |

Steps 7–9 take about 1 hour on 2 CPU cores; everything else takes seconds. Trained networks are saved in `models/`, so steps 10–12 run without retraining.

## Data

| | Hinton family trees | Alyawarra kinships |
|---|---|---|
| People | 24 | 104 |
| Relations | 12 | 25 kinship terms |
| Facts | 112 | 10,686 |
| Queries (person, relation) | 104 | 1,739 |
| Raw file | `data/raw/kinship/kinship.data` (UCI Kinship, doi:10.24432/C5WS4D) | `data/raw/alyawarra_kin.db` (Denham 1973, as used by Kemp et al. 2006) |

Each fact is (person A, relation, person B). The task is multi-label: given A and the relation, score every person, where every B that completes a fact is correct. Only 15% of Alyawarra queries have a single answer, and the median is 5.

## Method

- **Inputs:** one-hot person + one-hot relation, as in the paper. There are no hand-made features, because the point is that the network builds its own.
- **Models:** (1) logistic regression baseline with no hidden layer, (2) the paper's 5-layer network (6-unit person and relation codes → 12 central units → 6 → one output per person), (3) the same network with width 24–192. "Width" is the central layer, and the code layers are half of it.
- **Training:** sigmoid units, binary cross-entropy, Adam (lr 0.01), 3,000 full-batch epochs, L2 on weights. The paper's gradient descent with momentum almost never left the "predict nobody" plateau (see RQ3), so it appears only in the seed study.
- **Selection:** width and L2 by mean 5-fold CV top-1 accuracy, and the decision threshold by pooled CV F1 (the same procedure as the baseline). The test split is used once.
- **Metrics:** filtered top-k accuracy (Hits@k), where a query's other correct answers are removed before ranking each one, plus per-query precision, recall and F1.

## Code layout

```
src/inspect_*.py, eda_*.py          data cleaning and exploration (EDA)
src/prepare_features.py             one-hot encoding
src/create_splits.py                shared query-level splits and CV folds
src/metrics.py, check_metrics.py    filtered Hits@k, precision/recall/F1
src/baseline_logistic.py, validate_logistic.py, tune_logistic.py, save_logistic.py, predict_logistic.py
                                    logistic regression baseline
src/nn_data.py                      loads the shared features and splits for the networks
src/nn_models.py                    the paper's 5-layer network and its training loop
src/nn_experiments.py               sweeps, test comparison, replication, seeds, probes
src/nn_figures.py, eda_reply_terms.py, plot_style.py
                                    figures
src/predict_nn.py                   inference from a trained network
src/export_demo.py                  builds the web demo
web/index.html, web/template.html, web/model.js
                                    the web demo (input → model → output)
models/                             trained networks
results/                            all metrics (JSON/CSV) and figures
```

## Notes and limitations

- **Demo model:** the demo network holds out four questions, and the one shipped gets all four right. Across 20 seeds it gets 2.75 of 4 right on average (all four in 4 seeds), so the demo shows a good case, not a typical one.
- **No "nobody" answers:** the networks were trained only on questions that have an answer, as in the paper. The demo therefore only offers relations each person actually has.
- **Probe labels:** probes use family-tree attributes taken from the paper's figure. We could not obtain gender or section labels for Alyawarra.
