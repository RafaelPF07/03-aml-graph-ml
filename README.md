# amlgraph

Anti-money-laundering detection on the public Elliptic Bitcoin transaction graph. Tabular
baselines and graph neural networks are compared under a strict temporal split, scored with
the metrics compliance teams use, and every alert comes with an explanation report.

> Status: scaffold. Results below are placeholders until the models are run.

## Problem

Banks and crypto businesses review alerts by hand, so the useful question is not "what is the
accuracy" but "how many illicit transactions do we catch for a given number of false alerts,
and can an analyst see why each one was flagged". Elliptic labels 2% of 203,769 Bitcoin
transactions as illicit and 21% as licit; the rest are unknown. The dataset spans 49 time
steps and includes a dark market shutdown at step 43 that breaks most models.

## What is in here

- Baselines: logistic regression, random forest, histogram gradient boosting.
- Graph models: a GCN layer written from scratch in PyTorch (normalised adjacency
  `D^-1/2 (A+I) D^-1/2`), then PyG GCN, GraphSAGE and GAT.
- Evaluation: train on early steps, validate on the next block, test on later steps; threshold
  fixed on validation at a target false-positive rate; PR-AUC, recall at 1% FPR, illicit
  precision/recall/F1, alert volume per time step, F1 before and after step 43.
- Class imbalance: weighted BCE and focal loss, written by hand.
- Explanations: SHAP (trees), GNNExplainer (GNNs), neighbourhood summaries, fixed reason codes,
  one Markdown report per alert.

## Results (placeholders)

| Model | PR-AUC | Recall @ 1% FPR (val threshold) | Illicit F1 | F1 steps 35-42 | F1 steps 43-49 | Alerts / step |
|---|---|---|---|---|---|---|
| Logistic regression | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Random forest | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Gradient boosting | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| GCN (scratch) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| GCN (PyG) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| GraphSAGE | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| GAT | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

Figures to add in `reports/`: PR curves, F1 by time step with the step-43 line, alert volume
per step, one example alert report.

## Run it (Windows, PowerShell)

```powershell
.\setup.ps1
uv run amlgraph download
uv run amlgraph run configs\rf.yaml
uv run amlgraph run configs\gcn.yaml
```

`uv run amlgraph run configs\smoke.yaml` runs the whole pipeline on synthetic data in seconds.

## Data and licence

Elliptic Data Set, Kaggle `ellipticco/elliptic-data-set`, licence CC BY-NC-ND 4.0. Used here
for non-commercial research. The data is not included in this repository and must not be
redistributed. Please cite Elliptic (www.elliptic.co) and:

M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, C. E. Leiserson.
"Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for
Financial Forensics." KDD '19 Workshop on Anomaly Detection in Finance. arXiv:1908.02591.

## Limitations

Labels come from Elliptic's own attribution and unknown nodes include illicit ones, so
precision is approximate. Reports rank transactions for human review; they are not findings.
False positives in real AML systems freeze accounts of ordinary people, so alert volume and
precision matter as much as recall. This is a research prototype, not a compliance tool.
