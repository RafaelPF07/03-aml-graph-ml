# amlgraph

Anti-money-laundering detection on the public Elliptic Bitcoin transaction graph. Tabular models
and graph neural networks are compared under a strict temporal split, scored with the measures
compliance teams use, and top alerts come with an explanation report.

> **Who wrote what.** The code in this repository, including the core modules, was written by Claude
> (Anthropic) at Rafael's request; see `docs/DECISIONS.md` D7. `docs/STUDY_NOTES.md` explains
> each core function and sets exercises for re-implementing it.

## Problem

Banks and crypto businesses review alerts by hand, so the useful question is how many illicit
transactions are caught for a given number of false alerts, and whether an analyst can see why
each one was flagged. Elliptic labels 2% of 203,769 Bitcoin transactions as illicit and 21% as
licit; the rest are unknown.

## Findings

1. **Tree models beat every graph neural network here, by a wide margin.** Test PR-AUC: gradient
   boosting 0.802, random forest 0.766, best GNN (GraphSAGE) 0.621. The GNNs had a small tuning
   budget (below), but the gap to boosting is about 0.18 against a seed-to-seed spread of 0.02.
2. **All models fail after the dark market shutdown at time step 43.** Random forest F1 falls from
   0.874 to 0.021.
3. **A 1% false-positive budget set on validation did not hold on test** for gradient boosting:
   the realised rate was 2.0%.

## Results

Train on steps 1-30, choose threshold and settings on 31-34, test once on 35-49. Mean ± standard
deviation over seeds 42, 43, 44 (boosting gives the same result for every seed; logistic
regression was run once). Threshold: lowest with FPR <= 1% on validation.

<!-- results:start (written by scripts/readme_numbers.py) -->
| Model (all features) | PR-AUC | Recall at val threshold | Realised FPR | F1 | F1 steps 35-42 | F1 steps 43-49 | Alerts/step, labelled (all) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gradient boosting | 0.802 | 0.739 | 1.98% | 0.730 | 0.847 ± 0.000 | 0.044 ± 0.000 | 74 (725) |
| Random forest | 0.766 ± 0.001 | 0.718 ± 0.004 | 1.28% | 0.755 ± 0.027 | 0.874 ± 0.019 | 0.021 ± 0.003 | 65 (462) |
| GraphSAGE | 0.621 ± 0.016 | 0.509 ± 0.012 | 1.04% | 0.614 ± 0.024 | 0.689 ± 0.025 | 0.013 ± 0.006 | 48 (210) |
| GAT | 0.530 ± 0.047 | 0.311 ± 0.099 | 0.76% | 0.432 ± 0.096 | 0.488 ± 0.106 | 0.000 | 30 (97) |
| GCN (from scratch) | 0.497 ± 0.052 | 0.282 ± 0.018 | 0.76% | 0.406 ± 0.030 | 0.476 ± 0.026 | 0.009 ± 0.001 | 28 (99) |
| GCN (PyG) | 0.464 ± 0.052 | 0.256 ± 0.021 | 0.84% | 0.372 ± 0.034 | 0.443 ± 0.031 | 0.008 ± 0.001 | 27 (94) |
| Logistic regression | 0.211 | 0.069 | 2.96% | 0.093 | 0.121 | 0.018 | 36 (208) |
<!-- results:end -->

A random ranking would score about 0.065 PR-AUC (the illicit share of labelled test nodes).
Full tables, including oracle recall at 1% FPR: [`reports/results.md`](reports/results.md).

![PR curves](reports/pr_curves.png)
![F1 by time step](reports/f1_by_step.png)
![Alert volume](reports/alert_volume.png)

**Paper replication.** Trained on steps 1-34 with a 0.5 cut-off, as in Weber et al., the random
forest reaches illicit F1 0.806 ± 0.003; they report 0.788. With steps 31-34 held out for
validation it drops to 0.684 ± 0.050, through lower precision.

**Local features only** (no neighbour aggregates), PR-AUC: boosting 0.779, forest 0.750 ± 0.002,
GraphSAGE 0.557 ± 0.031. The GNN does not make up for the missing neighbour columns.

**Loss.** GraphSAGE with focal loss: 0.638 ± 0.022, against 0.621 ± 0.016 with weighted BCE. The
difference is within the seed spread, so neither is better on this evidence.

**Scratch GCN.** The layer matches PyG's `GCNConv` to 1e-5. The two rows above differ because the
libraries draw different starting weights; from identical weights, full training ends at 0.473
(scratch) and 0.488 (PyG).

**Seed sensitivity of the forest.** Test PR-AUC hardly moves (0.765 to 0.767), but validation F1 is
0.955, 0.918 and 0.776 for seeds 42, 43 and 44, with thresholds 0.50, 0.52 and 0.58. The cause is a
block of 130 illicit validation transactions that every forest scores alike, near the
cut-off: about 0.55 with seeds 42 and 43 but 0.43 with seed 44. The 1% budget allows 24 false alerts,
so the threshold sits just above the 25th highest licit score, and the whole block lands on one
side of it or the other. With 500 trees instead of 50 the spread
shrinks but does not vanish (validation F1 0.956, 0.956 and 0.909). The headline runs keep the paper's 50. Details: [`reports/checks/forest_seed_check.txt`](reports/checks/forest_seed_check.txt).

### What happened at step 43

A large dark market closed around time step 43, and every model stopped working. Random forest
found 85% of labelled illicit transactions in steps 35-42 but only 3 of 169 in steps 43-49. This is
not just a badly placed threshold: its PR-AUC falls from 0.895 to 0.033, close to the 0.025 that
random ranking would give, so illicit transactions no longer rank above licit ones. Alerts also
thin out, from about 108 to 17 per step on labelled transactions, and nearly all that remain are
false. A team watching alert volume alone could read that as good news. Retraining on
steps 1-40 did not repair steps 45-49 (F1 0.037 for the forest, 0.206 for boosting, 0.029 for
GraphSAGE). That fold contains no post-shutdown training examples, so these runs do not show
whether fresh labels would fix it. With only 169 illicit labels in seven steps, any claimed fix would need
strong evidence. Walk-forward results: [`reports/walkforward.md`](reports/walkforward.md).

### Is the score too good?

Validation PR-AUC is 0.99 for boosting, so leakage was checked (`scripts/leakage_checks.py`, output in
[`reports/checks/leakage_checks.txt`](reports/checks/leakage_checks.txt)): no edges between time
steps, no test row identical to a training row, and a forest trained on shuffled labels falls to
0.05. The same forest with a random split scores 0.97 instead of 0.77, which is why papers using random
splits look better. Two thirds of the validation illicit nodes sit in one easy step (32), so
validation is a weak guide to test.

## Explanations

Each run can write its top alerts as Markdown: score against threshold, fixed reason codes, top
features, and neighbours using only labels known at the end of validation. Three examples, the
top-ranked alert of each model, are in [`reports/alerts_example/`](reports/alerts_example/).

- SHAP values plus the base value reproduce the model output for all 20 alerts (largest error 2e-15
  for the forest, 1e-14 for boosting).
- GNNExplainer is not stable: over 3 seeds on the top 3 GraphSAGE alerts, the top-5 feature lists
  overlap by 0.36 on average (Jaccard, 1 = identical). Treat it as a hint.
- Neighbour reason codes never fire on test alerts, because no edge leaves a time step and labels
  after step 34 are hidden.

## How it works

```
CSV files -> graph -> temporal split -> model (trees | GNN on steps 1-34 only)
          -> threshold frozen on validation -> test metrics and per-step table
          -> top alerts -> SHAP / GNNExplainer + neighbours -> Markdown reports
```

The GCN layer, losses, metrics and threshold rules are written out by hand and checked against PyG,
PyTorch and scikit-learn.

## Run it (Windows, PowerShell)

```powershell
.\setup.ps1
uv run amlgraph download                      # 146 MB zipped, 700 MB on disk
uv run amlgraph run configs\rf.yaml --seeds 42 43 44
uv run amlgraph summarise --figures rf_all hgb_all sage_all
```

`uv run amlgraph run configs\smoke.yaml` runs the pipeline on synthetic data in seconds. Every figure in this
file is checked against the saved runs by `scripts/readme_numbers.py`. The command for every row above is in [`reports/README.md`](reports/README.md).

## Limitations

- Labels come from Elliptic's own attribution, and some unknown nodes are illicit, so precision is
  approximate. About 86% of the forest's alerts fall on unlabelled transactions.
- Only the GNN learning rate was tuned (3 values, 1 seed), and training was capped at 400
  epochs. A larger search could narrow the gap to the trees.
- One dataset, one test period, one regime break. Steps 45 and 46 have 5 and 2 illicit labels.
- Features are anonymised, so an analyst cannot act on a name like `local_53`.
- False positives in real AML systems freeze ordinary people's accounts, and people with the least
  access to finance are hit hardest. Reports rank transactions for human review; they are not findings. This is
  a research prototype, not a compliance tool.

## Data and licence

Elliptic Data Set, Kaggle `ellipticco/elliptic-data-set`, licence CC BY-NC-ND 4.0, used here for
non-commercial research. The data is not in this repository and must not be redistributed. Source:
Elliptic, www.elliptic.co. Please cite:

M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, C. E. Leiserson.
"Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for
Financial Forensics." KDD '19 Workshop on Anomaly Detection in Finance. arXiv:1908.02591.
