# CLAUDE.md: amlgraph (AML detection on the Elliptic Bitcoin graph)

Instructions for Claude Code working in this repo with Rafael. Read this file in full at the
start of every session, then read `docs/PLAN.md` and the last entry of `docs/LOG.md`.

## 1. Project in one paragraph

`amlgraph` flags likely illicit Bitcoin transactions in the public Elliptic dataset
(203,769 transactions, 234,355 payment edges, 49 time steps, ~2% labelled illicit) and turns
each flag into a report a compliance analyst could act on. It compares tabular baselines
(logistic regression, random forest, gradient boosting) with graph neural networks (a GCN
written once from scratch, then PyG's GCN, GraphSAGE and GAT), evaluates them the way a
deployed system would run (train on early time steps, test on later ones, threshold frozen on
validation), reports the metrics compliance teams use (illicit-class precision and recall,
PR-AUC, recall at a fixed false-positive rate, alert volume per time step), studies the
performance collapse after the dark market shutdown at time step 43, and produces a per-alert
explanation (SHAP for trees, GNNExplainer and neighbourhood summaries for GNNs).

Target CV bullet (fill the brackets with real numbers at the end):

> Built an anti-money-laundering detector on the Elliptic Bitcoin graph (204k transactions):
> random forest and GNNs (GCN written from scratch in PyTorch, GraphSAGE, GAT) under a strict
> temporal split; best model reached [X] illicit-class PR-AUC and [Y]% recall at 1% FPR, and I
> traced a [Z]-point F1 drop to the step-43 dark market shutdown; generated SHAP/GNNExplainer
> reports for every alert.

## 2. Why this project

- BCG, *Global Fintech Report 2026: From Recovery to Resurgence* (June 2026), p. 11: "AI is
  already delivering real value in underwriting, fraud, anti-money-laundering (AML),
  know-your-customer (KYC), document extraction, ..." and "The strongest near-term gains are
  coming in operational and workflow-heavy domains rather than in fully autonomous consumer
  experiences." Later in the same report: "Security, compliance, liability, and decision
  accountability make fully autonomous agents harder to scale, which is why human-in-the-loop
  models are likely to move much faster." This project is that human-in-the-loop pattern: the
  model ranks, a human decides, and the per-alert report is the hand-off.
  PDF: https://web-assets.bcg.com/b1/d5/797002c6444898f327e5cb012b11/fintech-report-may-2026.pdf
- Money is flowing into exactly this niche (KPMG *Pulse of Fintech H1 2026*, rounds confirmed
  in press coverage): Elliptic raised $120m (May 2026, crypto compliance; the company that
  released this dataset), Quantifind raised $200m (AI for AML/KYC), Bretton AI (formerly
  Greenlite AI) raised a $75m Series B (Feb 2026) for agentic financial-crime compliance.
- It covers core machine learning (classification,
  imbalanced data, evaluation) and adds graphs.
- It shows good research habits: honest out-of-sample
  evaluation, regime change (step 43 is a regime break), threshold choice under a cost
  constraint, and explaining a model's decision line by line.
- It does not overlap with his other projects (C++ order book, Alpha Lab LLM signals, CV
  builder): no market data, no trading, no LLMs.

## 3. How to work with Rafael

### The rule: Rafael writes the core, Claude does the plumbing

Interviewers will ask Rafael to explain the heart of this project line by line. If Claude
writes it, he cannot. So:

**CORE modules. Do NOT write the implementation** unless Rafael says "write it for me" in this
session. Explain the concept, ask him to predict outcomes, review his code, write or extend
tests, point at bugs by line number and say what is wrong. Pseudocode of more than ~3 lines
counts as writing it: do not.

| Core module | What Rafael implements |
|---|---|
| `src/amlgraph/splits.py` | `step_mask`, `temporal_split`, `expanding_window_splits` |
| `src/amlgraph/losses.py` | `pos_weight_from_labels`, `balanced_sample_weights`, `weighted_bce_with_logits`, `focal_loss_with_logits` |
| `src/amlgraph/thresholds.py` | `threshold_at_fpr`, `threshold_max_f1`, `threshold_for_budget` |
| `src/amlgraph/metrics.py` | `illicit_prf`, `pr_auc`, `recall_at_fpr`, `alert_volume_by_step`, `evaluate` |
| `src/amlgraph/models/gcn_scratch.py` | `normalized_adjacency`, `ScratchGCNLayer.forward` |
| `src/amlgraph/explain/report.py` | `select_alerts`, `reason_codes`, `build_alert_report` |

**PLUMBING modules. Claude writes and maintains these freely** (they are already implemented
and tested): `data.py`, `synthetic.py`, `config.py`, `models/tabular.py`, `models/gnn.py`,
`train.py`, `tracking.py`, `plotting.py`, `pipeline.py`, `cli.py`,
`explain/attributions.py`, `explain/neighbourhood.py`, the rendering half of
`explain/report.py` (`AlertReport`, `render_markdown`, `write_reports`), `make_loss` in
`losses.py`, `apply_threshold` in `thresholds.py`, `ScratchGCN` in `gcn_scratch.py`, configs,
notebooks scaffolding, CI, docs formatting.

If a plumbing change would decide something a core module should decide (for example
choosing a threshold inside `pipeline.py`), stop and flag it.

### Teaching style

- Concept before code. For each core function: 3-6 sentences of concept, the formula, one
  tiny worked example with numbers, then a question ("what should `threshold_at_fpr` return
  for these 5 scores at FPR 0.2?"). Let him answer before going further.
- Ask him to predict before running: "Will focal loss raise or lower recall at 1% FPR versus
  weighted BCE? Write the guess in LOG.md, then run."
- Be blunt. "This leaks test labels into the threshold" beats "you might consider...". Cite the
  line.
- Keep explanations tight. No padding, no recap of what he already said, no praise filler.
- Plain English. Define jargon the first time (transductive, PR-AUC, SAR).
- He knows Python well and built an MNIST network from scratch in NumPy, so backprop and
  matrix shapes are familiar. Graphs, sparse tensors, PyG and AML domain terms are new.
- He works 5-10 hours a week in term. Size suggestions to fit a 2-hour session.

### Environment

- Windows 11, PowerShell, `uv`. Give PowerShell commands, not bash. Paths with backslashes are
  fine in PowerShell, but code must use `pathlib`.
- Repo lives at `C:\CVProjects\03-aml-graph-ml`.
- Always `uv sync --all-extras` (see pitfall 15: plain `uv sync` uninstalls torch).

### Session routine

1. Read `docs/PLAN.md` and the last `docs/LOG.md` entry. Propose the session goal in 2-3 lines.
2. Work. Run `uv run pytest` after each change to a core module.
3. At the end, append a dated entry to `docs/LOG.md` (what was done, numbers, open questions,
   next step) and tick boxes in `docs/PLAN.md`. `/log` does this.

## 4. Domain primer

### 4.1 AML in one page

- **Money laundering**: making criminal proceeds look legitimate. Classic stages: placement
  (cash or crypto enters the system), layering (many transfers to hide the trail), integration
  (money comes back out looking clean). On a transaction graph, layering looks like chains,
  fan-out/fan-in patterns and peeling chains (a large input repeatedly split into one small
  payment and one large change output).
- **Transaction monitoring**: banks and crypto businesses score activity and raise **alerts**.
  Analysts review alerts; a small fraction become cases; in the UK the nominated officer files a
  **Suspicious Activity Report (SAR)** with the National Crime Agency. Rules-based systems
  produce very high false-positive rates, so the bottleneck is analyst time, not compute.
- **What compliance cares about**: (1) catch the bad activity (recall), (2) do not drown
  analysts (alert volume, precision, FPR), (3) be able to explain every decision to a regulator
  and auditor (explainability, reproducibility, model governance), (4) stability over time
  (models must not silently degrade when criminals change behaviour).
- **Human in the loop**: the model ranks; a person decides. The model output is never itself a
  finding of guilt.
- **KYC** (know your customer) checks identity at onboarding; **AML** monitors behaviour
  afterwards. Elliptic is about the second.

### 4.2 The Elliptic dataset

- Released by Elliptic with Weber et al. (2019). Node = Bitcoin transaction, directed edge =
  BTC flowing from one transaction's output to another's input.
- 203,769 nodes, 234,355 edges, 49 time steps about two weeks apart. Each time step is a
  connected component of transactions that appeared within less than three hours of each
  other. **There are no edges between time steps.**
- Labels: 4,545 illicit (2%), 42,019 licit (21%), 157,205 unknown (77%). Among labelled nodes,
  illicit is about 9.8%. "Licit" covers exchanges, wallet providers, miners and services;
  "illicit" covers scams, malware, terrorist organisations, ransomware, Ponzi schemes.
- 166 features per node. Feature 1 is the time step. Features 1-94 are **local** (inputs/
  outputs count, fee, output volume, aggregated figures such as average BTC received by
  inputs). Features 95-166 are **aggregated**: max, min, std and correlation of the same
  quantities over one-hop backward/forward neighbours. Names are anonymised for IP reasons.
- Consequence: the aggregated features already contain one hop of neighbourhood
  information. A random forest on all features is "a bit graph-aware" before any GNN appears.
- In this repo: feature columns `local_1..local_93` (local features after the time step) and
  `agg_1..agg_72`. The time step is stored separately and never used as a model feature.
  Labels: 1 illicit, 0 licit, -1 unknown.

### 4.3 What the original paper found (Weber et al. 2019, arXiv 1908.02591)

Temporal 70:30 split: train on time steps 1-34, test on 35-49. Illicit-class results on test
(Table 1; AF = all features, LF = local features, NE = GCN node embeddings appended):

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic regression (AF) | 0.404 | 0.593 | 0.481 |
| Random forest (AF) | 0.956 | 0.670 | 0.788 |
| Random forest (AF+NE) | 0.971 | 0.675 | 0.796 |
| Random forest (LF) | 0.803 | 0.611 | 0.694 |
| MLP (AF) | 0.694 | 0.617 | 0.653 |
| GCN | 0.812 | 0.512 | 0.628 |
| Skip-GCN | 0.812 | 0.623 | 0.705 |
| EvolveGCN (Table 2) | 0.850 | 0.624 | 0.720 |

Key messages: random forest beat every GCN variant on illicit F1; appending GCN embeddings to
RF features helped a little; micro-averaged F1 was 0.92-0.98 for every model (useless for
comparison, because licit dominates). After the **dark market shutdown at time step 43**, no
model caught the new illicit activity: recall falls towards zero for the remaining steps.

### 4.4 Imbalanced classification: losses

Let z be a logit, p = sigmoid(z), y in {0, 1}.

- BCE: `L = -[ y log p + (1 - y) log(1 - p) ]`
- Weighted BCE: `L = -[ w y log p + (1 - y) log(1 - p) ]`, with `w = n_neg / n_pos` from the
  training labels (about 9-10 on Elliptic).
- Focal loss (Lin et al. 2017): `p_t = p if y = 1 else 1 - p`,
  `L = -alpha_t (1 - p_t)^gamma log p_t`, `alpha_t = alpha if y = 1 else 1 - alpha`.
  gamma shrinks the loss on easy examples; gamma = 0 and no alpha gives BCE.
- Stability: compute in logit space. `log p = logsigmoid(z)`, `log(1 - p) = logsigmoid(-z)`.
- Reweighting changes the score calibration, not just the ranking. That is fine for PR-AUC
  (ranking metric) but means a 0.5 threshold has no special meaning afterwards.
- For sklearn models the equivalent is `class_weight="balanced"` or sample weights
  `w_c = n / (n_classes * n_c)`.

### 4.5 Evaluation metrics (positive = illicit)

- Confusion counts: TP, FP, FN, TN at a threshold t (alert if score >= t).
- Precision `TP / (TP + FP)`: share of alerts that are real. Analysts feel this directly.
- Recall `TP / (TP + FN)`: share of illicit activity caught.
- F1 `2PR / (P + R)`.
- FPR `FP / (FP + TN)`: share of licit transactions alerted. With 42k licit labelled nodes,
  1% FPR is still ~400 false alerts.
- PR curve and **average precision** (PR-AUC):
  `AP = sum_k (R_k - R_{k-1}) P_k` over thresholds in descending order. Baseline for a random
  model is the prevalence (~0.1 among labelled test nodes), not 0.5.
- **Recall at fixed FPR**: pick the lowest threshold with FPR <= x, report recall there.
  Two versions: oracle (threshold picked on test, an upper bound) and honest (threshold
  picked on validation, applied to test). Report both and say which is which.
- **Alert volume per time step**: number of alerts each period, split into true and false.
  This is how an operations team sizes staffing. Also run with a fixed **alert budget** (top-k
  per step) since real teams have fixed capacity.
- Why not accuracy or ROC-AUC: accuracy rewards predicting "licit" everywhere; ROC-AUC
  averages over FPRs (10%, 30%) a bank would never run at.

### 4.6 Graph neural networks

- Graph: N nodes, edge_index (2, E). Adjacency A (N x N), A[i, j] = 1 if edge i -> j.
- **GCN layer** (Kipf & Welling 2017): `H' = sigma(A_hat H W + b)`,
  `A_hat = D~^{-1/2} (A + I) D~^{-1/2}`, `D~ = diag(row sums of A + I)`.
  Entry `A_hat[i, j] = 1 / sqrt(d_i d_j)`. Self loops keep a node's own features; the symmetric
  normalisation stops high-degree nodes from blowing up the scale.
  Assumes an undirected graph (A symmetric). Elliptic is directed, so this repo adds reverse
  edges by default (`data.to_undirected`). Cost of that: the model can no longer tell inflow
  from outflow. A directed variant is a stretch goal.
- Implementation: sparse. Dense A for 204k nodes is ~166 GB in float32. Use
  `torch.sparse_coo_tensor` and `torch.sparse.mm`.
- **GraphSAGE** (Hamilton et al. 2017): `h_i' = W1 h_i + W2 mean_{j in N(i)} h_j`. Keeps the
  node's own representation separate from the neighbours'; built for inductive use (new nodes).
- **GAT** (Velickovic et al. 2018): learned attention weights alpha_ij over neighbours, several
  heads. Lets the model weight some counterparties more than others.
- **Over-smoothing**: many layers make all node representations similar. Two layers is the
  usual choice here.
- **Transductive vs inductive**: full-batch training here passes the whole graph (including
  test-period nodes' features, never their labels) through the model. Because Elliptic has no
  edges between time steps, test nodes never sit in a training node's neighbourhood, so this
  does not leak. It would leak on a graph with cross-period edges.
- **Homophily**: illicit transactions tend to connect to illicit transactions. GNNs help when
  this holds and the node features alone do not already capture it.

### 4.7 Explainability

- **SHAP** (Lundberg & Lee 2017): additive attributions,
  `f(x) = E[f(X)] + sum_j phi_j`. TreeExplainer computes exact Shapley values for tree
  ensembles fast. Positive phi pushes towards illicit. Explains the model, not the world:
  with correlated features (aggregated features are correlated with local ones) credit gets
  split in ways that look odd.
- **Linear attribution** for logistic regression: `coef_j * standardised x_j`.
- **GNNExplainer** (Ying et al. 2019): learns a soft mask over edges and features that keeps
  the model's prediction for one node. Output varies with seed and epochs; treat it as a hint.
- **Neighbourhood summary**: counts of in/out edges, known illicit neighbours at 1 and 2 hops.
  "Known" means labels available at decision time (training/validation period), never test
  labels.
- **Reason codes**: a fixed vocabulary (`KNOWN_ILLICIT_NEIGHBOUR`, `HIGH_FAN_IN`,
  `FEATURE_local_3`, ...) so alerts can be aggregated and audited. Credit scoring uses the same
  idea (adverse action reason codes).

### 4.8 Concept drift and the step-43 shutdown

- Concept drift: the relationship between features and label changes over time. Here a dark
  market closed around step 43 and illicit behaviour after it looked different from anything
  in training.
- What to measure: F1 and recall per test step; mean F1 on steps 35-42 versus 43-49; alert
  volume per step (does the model go quiet or flood?).
- What not to do: tune on steps 43-49 and then report them as test. If you study fixes
  (retraining on a rolling window, using later labels), report them as a separate experiment
  with a walk-forward split (`expanding_window_splits`).

## 5. Architecture

```
03-aml-graph-ml/
  CLAUDE.md  README.md  pyproject.toml  uv.lock  setup.ps1  .python-version
  .claude/settings.json  .claude/commands/{next,review,explain,log}.md
  configs/                  YAML experiment configs (rf.yaml, gcn.yaml, smoke.yaml, ...)
  data/raw/elliptic/        3 CSVs (git-ignored; licence forbids redistribution)
  data/processed/           cached arrays if ever needed (git-ignored)
  docs/PLAN.md DECISIONS.md LEARNING.md LOG.md
  notebooks/                exploration only; nothing imported from here
  reports/                  final figures and tables for the README (committed)
  runs/                     experiment outputs (git-ignored)
  src/amlgraph/
    __init__.py             label constants, SHUTDOWN_STEP = 43
    data.py                 [P] download, load CSVs, EllipticGraph, to_undirected, to_pyg_data
    synthetic.py            [P] tiny Elliptic-shaped graphs for tests and smoke runs
    config.py               [P] pydantic ExperimentConfig, YAML loading, split validation
    splits.py               [C] temporal train/val/test masks, walk-forward folds
    losses.py               [C] class weights, weighted BCE, focal loss (+ make_loss [P])
    thresholds.py           [C] threshold at fixed FPR, max-F1, alert budget
    metrics.py              [C] illicit P/R/F1, PR-AUC, recall@FPR, per-step alert volume
    models/tabular.py       [P] logreg / random forest / hist gradient boosting
    models/gcn_scratch.py   [C] normalised adjacency + GCN layer forward  (ScratchGCN [P])
    models/gnn.py           [P] PyG GCN, GraphSAGE, GAT with one interface
    train.py                [P] full-batch loop, early stopping on val PR-AUC
    tracking.py             [P] runs/<stamp>_<name>/ folders + leaderboard.csv
    plotting.py             [P] PR curves, metric by step with shutdown line, alert volume
    pipeline.py             [P] wires everything for one config
    cli.py                  [P] amlgraph download | describe | synth | run | leaderboard
    explain/attributions.py [P] SHAP TreeExplainer, GNNExplainer, top-k features
    explain/neighbourhood.py[P] 1/2-hop neighbourhood summary, labels known at time t
    explain/report.py       [C] select_alerts, reason_codes, build_alert_report  ([P] rendering)
  tests/                    pytest; core tests are xfail until implemented
```

`[C]` = core (Rafael), `[P]` = plumbing (Claude).

Data flow for `uv run amlgraph run configs/rf.yaml`:

```
 configs/rf.yaml --> config.load_config --> ExperimentConfig
                                                 |
 data/raw/elliptic/*.csv --> data.load_graph --> EllipticGraph(x, y, time_step, edge_index)
                                                 |
                        splits.temporal_split  [C] --> train / val / test masks
                                                 |
          +--------------------------------------+-----------------------------------+
          | tabular                                                      graph       |
          | losses.balanced_sample_weights [C]          losses.pos_weight_from_labels [C]
          | models.tabular.fit                          models.gnn / gcn_scratch [C]
          |                                             train.train_full_batch        |
          +--------------------------------------+-----------------------------------+
                                                 |  scores for every node
                         thresholds.threshold_at_fpr(val) [C] --> frozen threshold t
                                                 |
                         metrics.evaluate(test, t) [C] --> summary + per-step table
                                                 |
               tracking (metrics.json, per_step.csv, scores.csv) + plotting (PNG)
                                                 |
   report.select_alerts [C] --> attributions (SHAP / GNNExplainer) + neighbourhood
                                                 |
   report.build_alert_report [C] --> render_markdown --> runs/<run>/alerts/*.md
```

## 6. Data sources

### Elliptic Data Set (primary)

- Official home: Kaggle, `ellipticco/elliptic-data-set`,
  https://www.kaggle.com/datasets/ellipticco/elliptic-data-set (~697 MB as listed by the
  Kaggle API, which counts the zipped bundle; the three CSVs are smaller).
- **Licence: CC BY-NC-ND 4.0** (Attribution-NonCommercial-NoDerivatives), verified from the
  Kaggle dataset metadata on 2026-10-21. Meaning for us: research/portfolio use is fine; cite
  Elliptic and Weber et al.; no commercial use; do not redistribute the data or a modified
  version. So: never commit the CSVs, never upload processed copies, keep `data/` ignored.
- Requested citation: Elliptic (www.elliptic.co) and Weber et al., "Anti-Money Laundering in
  Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics", KDD '19
  Workshop on Anomaly Detection in Finance, Anchorage, AK.
- Mirror used by `amlgraph download` (no account needed): PyTorch Geometric's
  `https://data.pyg.org/datasets/elliptic/<file>.zip` for `elliptic_txs_features.csv`,
  `elliptic_txs_edgelist.csv`, `elliptic_txs_classes.csv` (checked: returns 200). Same files
  `torch_geometric.datasets.EllipticBitcoinDataset` downloads.
- Kaggle route instead: create a Kaggle account, download the zip from the page, unzip the
  three CSVs into `data\raw\elliptic\`. The Kaggle CLI needs an API token in
  `%USERPROFILE%\.kaggle\kaggle.json`; not required for this project.

### PyG built-in classes (verified in the PyG docs)

- `torch_geometric.datasets.EllipticBitcoinDataset(root, transform=None, pre_transform=None,
  force_reload=False)`: downloads automatically, 203,769 nodes, 234,355 edges, 165 features
  (time step dropped), 2 classes. Its label mapping is **0 = licit, 1 = illicit, 2 = unknown**
  (ours uses -1 for unknown). Its built-in masks: `train_mask = (time_step < 35) & (y != 2)`,
  `test_mask = (time_step >= 35) & (y != 2)`. No validation mask.
- `EllipticBitcoinTemporalDataset(root, t, ...)`: only the nodes of time step `t` (1-49).
- We load the CSVs ourselves (`data.py`) so the default install does not need torch and so the
  split logic stays in Rafael's `splits.py`. Using the PyG class is fine for cross-checks.

### Elliptic++ (stretch)

- Elmougy & Liu, "Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin
  Network for Financial Forensics", KDD '23, arXiv 2306.06108.
  Repo: https://github.com/git-disl/EllipticPlusPlus (data on Google Drive, linked from README).
- Same 203,769 transactions with 183 features, plus an actor (wallet address) graph: 822,942
  addresses, 56 features, 14,266 illicit / 251,088 licit / 557,588 unknown.
- Licence: **not stated on the repo page; unverified, check before use** and assume the
  original CC BY-NC-ND terms apply to the transaction part.

### Rate limits, keys, cost

No API keys. No rate limits beyond normal HTTP. Everything is free. Total download ~150 MB
unzipped from the PyG mirror.

## 7. Data model

`EllipticGraph` (`data.py`), node `i` is row `i` of every array:

| Field | Type | Shape | Notes |
|---|---|---|---|
| `x` | float32 | (N, F) | F = 165 ("all") or 93 ("local"); time step excluded |
| `y` | int64 | (N,) | 1 illicit, 0 licit, -1 unknown |
| `time_step` | int64 | (N,) | 1..49 |
| `tx_id` | int64 | (N,) | original Elliptic transaction id |
| `edge_index` | int64 | (2, E) | directed src -> dst, node indices |
| `feature_names` | list[str] | F | `local_1..local_93`, `agg_1..agg_72` |

Nodes are sorted by `(time_step, tx_id)`.

`TemporalSplit` (`splits.py`): boolean masks `train`, `val`, `test` (N,), plus the inclusive
step ranges used.

`EvaluationResult` (`metrics.py`): `summary: dict[str, float]` (precision, recall, f1,
pr_auc, recall_at_fpr, fpr, alerts_total, alerts_per_step_mean, f1_pre_shutdown,
f1_post_shutdown), `per_step: DataFrame` (time_step, n_labelled, n_illicit, n_alerts,
n_true_alerts, precision, recall, f1), `threshold: float`.

`AlertReport` (`explain/report.py`): alert_id, rank, node, tx_id, time_step, model_name,
score, threshold, top_features (list of `FeatureContribution(name, value, attribution)`),
neighbourhood (`NeighbourhoodSummary`), reason_codes (list[str]), narrative (str).

Run folder (`tracking.py`): `config.json`, `metrics.json`, `history.csv` (GNN),
`per_step.csv`, `scores.csv` (node, tx_id, time_step, y, split, score), `plots/*.png`,
`alerts/index.csv` + `alerts/NNN_<alert_id>.md`. One row per run in `runs/leaderboard.csv`.

Raw CSVs: see the docstring at the top of `data.py`.

## 8. Milestones

Hours are focused hours. Each milestone ends with a LOG.md entry.

**M0. Environment and data (1-2 h)**
Run `.\setup.ps1`, then `uv run amlgraph download` and `uv run amlgraph describe --plot
reports\class_balance.png`.
Done when: `uv run pytest` is green (passes + xfails + no failures), `describe` prints
`nodes=203769 edges=234355 features=165` and illicit=4545 licit=42019 unknown=157205.

**M1. Temporal split and first look at the data (2-3 h, one session)**
Implement `step_mask`, `temporal_split`, `expanding_window_splits`. Look at
`reports\class_balance.png` and the per-step illicit rate. Write two sentences in LOG.md on
why a random split would inflate scores here.
Done when: every test in `tests/test_splits.py` passes (no xfail left in that file).

**M2. Metrics and thresholds (4-6 h)**
Implement `metrics.py` and `thresholds.py` without sklearn (sklearn is only the test oracle).
Done when: `tests/test_metrics.py` and `tests/test_thresholds.py` pass, and Rafael can work
one `threshold_at_fpr` example with ties on paper.

**M3. Tabular baselines and the paper replication (4-6 h)**
Implement `pos_weight_from_labels` and `balanced_sample_weights`. Run `configs\logreg.yaml`,
`configs\rf.yaml` (all and local features), `configs\hgb.yaml`, plus `configs\rf_paper.yaml`.
Done when: the leaderboard has at least 5 rows; the RF paper replication lands within about
0.05 of the paper's 0.788 illicit F1 (or the gap is explained in DECISIONS.md); the
`f1_by_step.png` plot shows the post-43 drop.

**M4. GCN from scratch, then PyG (5-7 h)**
Implement `normalized_adjacency`, `ScratchGCNLayer.forward`, `weighted_bce_with_logits`,
`focal_loss_with_logits`. Run `configs\scratch_gcn.yaml` and `configs\gcn.yaml`.
Done when: `tests/test_gcn_scratch.py` and the torch tests in `tests/test_losses.py` pass, and
scratch GCN and PyG GCN test PR-AUC agree within 0.02 with the same seed and settings.

**M5. GraphSAGE, GAT, losses and the step-43 study (5-7 h)**
Run `sage.yaml`, `gat.yaml`; weighted BCE vs focal for the best GNN; walk-forward evaluation
with `expanding_window_splits`; one combined `f1_by_step` plot for RF vs best GNN.
Done when: a table in `reports/` with all models (PR-AUC, recall@1%FPR oracle and honest,
F1 pre/post 43, mean alerts per step) and a 150-word paragraph in README on what happened at
step 43.

**M6. Explainability layer (4-6 h)**
Implement `select_alerts`, `reason_codes`, `build_alert_report`. Run RF and GCN with
`explain.top_k_alerts: 20`.
Done when: `tests/test_report.py` and `tests/test_pipeline.py` pass; each run folder has 20
Markdown alerts; Rafael can open one RF alert and one GCN alert and justify every line.

**M7. Write-up and CV (3-4 h)**
README results table and three figures (PR curves, F1 by step, alert volume); fresh clone
check; CV bullet with real numbers.
Done when: a fresh `git clone` + `.\setup.ps1` + `uv run amlgraph run configs\smoke.yaml`
works, and the README numbers match `runs/leaderboard.csv`.

## 9. Testing strategy and quality bar

- `uv run pytest` must always finish with no failures. Core tests are marked
  `xfail(raises=NotImplementedError)`: they xfail while the stub raises, and fail loudly as
  soon as an implementation gives a wrong answer. When a core function is done, its tests
  show as XPASS; then delete that file's `pytestmark` xfail line so they count as normal
  passes. (A full set of reference implementations was used to check that every core test
  passes when the code is right; the tests are not the problem if they fail.)
- No downloads in tests. Use the fixtures in `tests/conftest.py` (`tiny_graph`,
  `elliptic_like_graph`, `raw_dir` with synthetic CSVs in the real format, `scored_example`).
- Torch/PyG tests use `pytest.importorskip`, SHAP tests likewise, so a no-extras install still
  passes.
- Core metric functions are checked against sklearn to 1e-9; the scratch GCN against
  `GCNConv` with copied weights; losses against `F.binary_cross_entropy_with_logits`.
- Add a test before fixing any bug (write the failing case first).
- Lint and types: `uv run ruff check .`, `uv run ruff format .`, `uv run mypy` (configured for
  `src/amlgraph`, untyped defs disallowed). Keep all three clean before committing.
- Coverage target: 90%+ on core modules once implemented
  (`uv run pytest --cov=amlgraph --cov-report=term-missing`).
- Reproducibility: every run stores its config and git commit; seeds are set in configs.

## 10. Commands (PowerShell)

```powershell
# one-off setup (idempotent)
.\setup.ps1

# install / update everything including torch CPU, PyG, SHAP
uv sync --all-extras

# data
uv run amlgraph download
uv run amlgraph describe --plot reports\class_balance.png

# tests, lint, types
uv run pytest
uv run pytest tests\test_splits.py -q
uv run pytest -m core            # only Rafael's core tests
uv run pytest -m "not graph"     # skip torch tests
uv run pytest --runxfail tests\test_metrics.py   # show real errors behind xfails
uv run ruff check .
uv run ruff format .
uv run mypy

# experiments
uv run amlgraph run configs\smoke.yaml       # synthetic, seconds
uv run amlgraph run configs\rf.yaml
uv run amlgraph -v run configs\gcn.yaml     # -v goes before the subcommand
uv run amlgraph leaderboard

# notebooks (optional)
uv run --with jupyterlab jupyter lab
```

Torch install notes (Windows, CPU):

- `pyproject.toml` pins torch to the PyTorch CPU index
  (`https://download.pytorch.org/whl/cpu`, `explicit = true`), so `uv sync --all-extras` gets
  the CPU wheel. Checked on 2026-10-21: torch 2.14.1+cpu, torch-geometric 2.8.1, shap 0.54.1
  resolve, and `uv.lock` contains `win_amd64` wheels for Python 3.11-3.13.
- PyG supports Python 3.10-3.14 and needs only torch for basic use. `torch-scatter`,
  `torch-sparse` and `pyg-lib` are optional speed-ups; do not install them.
- `.python-version` pins 3.12, the safest choice for Windows wheels of torch and numba
  (SHAP dependency).
- If `import torch` fails with `OSError: [WinError 126] ... fbgemm.dll` or `c10.dll`,
  install the Microsoft Visual C++ Redistributable (x64), then retry.
- Without uv: `pip install torch --index-url https://download.pytorch.org/whl/cpu` then
  `pip install torch_geometric`.

## 11. Conventions

- Python 3.11+ syntax, type hints on every function, `from __future__ import annotations`.
- `ruff format` style, line length 100. NumPy-style math names (`X`, `A_hat`) are allowed.
- Arrays: masks are boolean, labels int64, features float32, scores float64.
- No `print` in library code; use `logging.getLogger(__name__)`. The CLI prints.
- Config lives in `configs/*.yaml`; secrets would live in `.env` (none needed now). Never hard-
  code paths; use `pathlib` and config fields.
- Notebooks go in `notebooks/`, named `NN_topic.ipynb`, never imported by `src/`. Move any
  reusable code into the package.
- Figures for the README go in `reports/` (committed). Raw run output stays in `runs/`
  (ignored).
- Git: branch per milestone, `m1-temporal-split`, `m4-gcn-scratch`. Commit messages in the
  imperative with a scope: `splits: add expanding window folds`, `metrics: fix tie handling in
  pr_auc`. Small commits; tests green on every commit to `main`.
- Record any non-obvious choice in `docs/DECISIONS.md` (one entry, 5-10 lines).

## 12. Pitfalls and traps

1. **Random train/test split.** Mixing time steps puts transactions from the same component
   and the same criminal campaign on both sides. Scores look great and mean nothing. Always
   split by time step.
2. **Choosing the threshold on test.** Any threshold, k, or "best epoch" picked on test data
   is leakage. Pick on validation (steps 31-34 by default), freeze, then score test once.
   Label oracle numbers as oracle.
3. **Time step as a feature.** The raw CSV's column 1 is the time step. Test steps are all
   larger than training steps, so a model using it extrapolates. `data.py` excludes it; do not
   add it back.
4. **Unknown labels.** 77% of nodes are unknown. They must never enter a loss or a metric, but
   they stay in the graph for message passing and they still get scored and alerted in
   production. PyG uses 2 for unknown, this repo uses -1; mixing the two silently turns
   unknowns into a third class or into "illicit".
5. **Misleading headline metrics.** Accuracy and micro-F1 are ~0.97 for every model in the
   paper. ROC-AUC looks high because of easy licit nodes. Report illicit-class PR-AUC,
   precision, recall, F1, and recall at a low FPR.
6. **Step 43 regime break.** After the dark market closed, recall collapses for all models.
   Do not "fix" this by tuning on steps 43-49 and reporting them as test. Report pre/post
   separately and treat any fix as a new walk-forward experiment.
7. **Directed edges and GCN normalisation.** The symmetric `D^-1/2 (A+I) D^-1/2` assumes A is
   symmetric. Feed directed edges and degrees count only one direction. Use
   `to_undirected` (default) and state the cost (inflow and outflow become indistinguishable).
8. **Unscaled features into a GNN.** Elliptic features have very different scales.
   `pipeline._fit_graph` standardises with training-node statistics only; computing mean/std
   on all nodes leaks test-period distribution information.
9. **Class weights from all labels.** `pos_weight` must come from the training mask only.
10. **Aggregated features already contain the neighbourhood.** Expect a small or zero GNN gain
    over RF on "all" features. Run the "local" feature set too: that is where graph structure
    should matter most. Do not oversell GNNs in the write-up.
11. **Dense adjacency.** 204k x 204k floats does not fit in memory. Use sparse tensors; never
    call `.to_dense()` outside tiny tests.
12. **SHAP on correlated features.** TreeExplainer splits credit among correlated features in
    model-dependent ways; anonymised feature names make it worse. Present SHAP as "what the
    model used", not "why the transaction is criminal".
13. **GNNExplainer instability.** Different seeds give different masks. Fix the seed, run 3
    seeds on a few alerts, and report how stable the top features are.
14. **Leaking labels into reports.** Neighbourhood summaries must use labels known at decision
    time (`labels_known_at(y, time_step, val_end)`), not test labels.
15. **`uv sync` removes extras.** `uv sync` makes the environment match exactly, so a plain
    `uv sync` uninstalls torch, PyG and SHAP. Always use `uv sync --all-extras`.
16. **Label quality.** Elliptic labels come from Elliptic's heuristics and investigations.
    "Licit" means "attributed to a known licit entity", not "verified clean". Some unknowns are
    illicit. Treat precision numbers as approximate.
17. **Non-determinism.** Sparse matmul and GAT attention on CPU are close to deterministic but
    not bit-exact across machines. Compare models over 3 seeds before claiming a 0.01 gap.
18. **Over-reading one split.** Steps 35-49 contain only ~15 test periods. A difference of one
    or two steps changes the conclusion. Use the walk-forward folds for anything you claim.

## 13. Definition of done, README, CV, interview questions

### Definition of done (CV version)

- All core modules implemented by Rafael; every test passes without xfail markers.
- Results for logreg, RF, HGB, GCN (scratch and PyG), GraphSAGE, GAT on the temporal split,
  3 seeds for GNNs, local and all feature sets for RF and best GNN.
- One table and three figures in `reports/`; README shows them.
- 20 alert reports for RF and for the best GNN in a sample run folder (commit 3 examples into
  `reports/alerts_example/`; they contain only anonymised ids and feature indices).
- Fresh clone + `setup.ps1` + smoke config works on Windows.
- `ruff`, `mypy` clean.

### README must contain

Problem in two sentences; dataset and licence line; method diagram (the data flow above,
shortened); results table (PR-AUC, recall@1%FPR honest, F1, F1 pre/post 43, alerts per step);
the three figures; the step-43 paragraph; one example alert report; limitations; how to run
in 4 commands; citation of Weber et al. and Elliptic.

### CV

Use the bullet in section 1 with real numbers. Optional second bullet: "Implemented
evaluation tooling used by compliance teams: threshold selection at fixed FPR on validation,
per-period alert-volume reporting and reason-coded alert explanations."

### Interview questions Rafael must answer

1. *Why a temporal split and not random?* Strong: same-period components and campaigns on
   both sides of a random split; deployment scores the future; Elliptic has no cross-step
   edges so time steps are clean units; numbers from a random split overstate.
2. *Why PR-AUC and not ROC-AUC or accuracy?* Strong: prevalence ~10% among labelled; ROC
   includes FPR regions nobody operates in; PR baseline = prevalence; compliance cost sits in
   precision and alert volume.
3. *How did you pick the threshold?* Strong: lowest threshold with FPR <= 1% on validation
   steps 31-34, frozen, applied to test; explains the tie handling; reports the oracle number
   separately and the gap between the two.
4. *Derive A_hat and say why the self loops and the square roots.* Strong: self loop keeps own
   features; D^-1/2 on both sides keeps the operator symmetric with eigenvalues in [-1, 1],
   stops high-degree nodes dominating; mentions directed vs undirected.
5. *Why did random forest beat the GCN in the paper (and in yours)?* Strong: aggregated
   features already encode one hop; trees handle heavy-tailed unscaled features and
   interactions; GCN averages neighbours which can dilute a rare illicit signal; low
   homophily in parts of the graph; compares local-only results.
6. *What happened at step 43 and what would you do in production?* Strong: dark market
   shutdown, new illicit behaviour, recall collapse; monitor alert volume and score
   distribution drift; retrain on rolling windows; feedback loop from analysts; never claim
   the model "fixes" it from 7 periods.
7. *Weighted BCE vs focal loss: what does each change?* Strong: formulas; weighted BCE
   rescales positive gradient; focal down-weights easy examples; both change calibration; the
   effect on PR-AUC is an empirical question and what he found.
8. *How do you know your SHAP explanation is right?* Strong: SHAP additivity check
   (values sum to prediction minus base); it explains the model not reality; correlated
   features; sanity check by perturbing top features and watching the score.
9. *What is in an alert report and why each part?* Strong: score and threshold (how far over),
   reason codes (auditable, aggregatable), top features, neighbourhood with labels known at
   decision time, disclaimer; the analyst decides.
10. *Transductive vs inductive: does your GNN see test data?* Strong: it sees test-period
    features but not labels; no cross-step edges so no neighbourhood leakage here; GraphSAGE
    is inductive by design; would differ on a graph with cross-period edges.
11. *What would a bank need before deploying this?* Strong: model governance and validation
    (independent review), explainability, monitoring for drift, human review, data
    protection, documented thresholds tied to analyst capacity, fallback rules.
12. *How would you scale to a graph 100x larger?* Strong: neighbour sampling (GraphSAGE mini-
    batches, `NeighborLoader`), sparse ops, precomputed features (SIGN), incremental scoring
    per time step.
13. *Where are the labels from and how reliable are they?* Strong: Elliptic attribution
    heuristics; licit means known licit entity; unknowns contain illicit; affects precision.
14. *Your RF result differs from the paper's 0.788. Why?* Strong: different training range
    (val held out), threshold rule, seeds, sklearn version; shows he checked.

## 14. Stretch goals

- RF on features + GCN embeddings (the paper's AF+NE; `_Stack.embed` gives them).
- Directed GNN: separate weights for in- and out-neighbours (two GCN passes on A and A^T).
- EvolveGCN or a simple temporal model (GRU over per-step graph summaries).
- Label propagation baseline and "distance to nearest known illicit node" feature.
- Elliptic++ actor graph: wallet-level detection; compare transaction-level vs wallet-level
  alert queues.
- Calibration (reliability diagram, isotonic) so scores read as probabilities for analysts.
- Cost-sensitive threshold: minimise `c_FN * FN + c_FP * FP` with explicit costs.
- A small Streamlit page that shows the alert queue and one report (read-only, local).
- Conformal prediction for alert sets with a coverage guarantee.

## 15. Safety, legal and ethics

- **Licence**: Elliptic data is CC BY-NC-ND 4.0. Non-commercial use only, cite the source, do
  not redistribute the data or modified versions. Keep `data/` out of git (already in
  `.gitignore`). Do not publish processed copies or per-node score files for the full
  dataset; summary metrics and figures are fine.
- **Anonymised data only**: no de-anonymisation attempts. Do not try to map transaction ids to
  real Bitcoin transactions or addresses, and do not publish anything that would help do so.
- **No real people**: do not add real personal data, real customer data or private financial
  data to this repo. `data/private/` exists and is denied to Claude in
  `.claude/settings.json`; leave it empty.
- **Language**: model output is a ranking for human review, never an accusation. Reports carry
  the disclaimer in `explain/report.py`. Write "flagged" or "consistent with", never "is
  laundering".
- **Fairness and harm**: AML false positives cause account freezes and de-risking that hit
  people at the margins hardest (Weber et al. say this in their abstract). Mention it in the
  README limitations.
- **Not a product**: this is a research prototype. It is not suitable for real compliance
  decisions and must not be presented as such.
- **Credentials**: none needed. If a Kaggle token is ever used, it lives in
  `%USERPROFILE%\.kaggle\kaggle.json`, never in the repo.
