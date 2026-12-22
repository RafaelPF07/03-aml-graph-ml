# Results and how to regenerate them

`results.md` / `results.csv` hold mean and standard deviation per experiment, `results_runs.csv` one
row per run (seed, git commit, run folder). `walkforward*` are the same for the expanding-window
folds. All are written by `uv run amlgraph summarise --figures rf_all hgb_all sage_all` from the
`metrics.json` files in `runs/` (git-ignored). `n/a` means the test block has no steps on that side
of step 43. No per-transaction scores are published here (dataset licence).

Every command starts with `uv run amlgraph`. `S` = `--seeds 42 43 44`.

| Experiment | Command |
|---|---|
| `logreg_all` | `run configs/logreg.yaml` |
| `logreg_local` | `run configs/logreg.yaml --set name=logreg_local data.feature_set=local` |
| `rf_all` | `run configs/rf.yaml S` |
| `rf_local` | `run configs/rf.yaml S --set name=rf_local data.feature_set=local` |
| `rf_paper` | `run configs/rf_paper.yaml S` |
| `rf_paper_refit` | `run configs/rf_paper_refit.yaml S` |
| `hgb_all` | `run configs/hgb.yaml S` |
| `hgb_local` | `run configs/hgb.yaml S --set name=hgb_local data.feature_set=local` |
| `scratch_gcn_all`, `gcn_all`, `sage_all`, `gat_all` | `run configs/<scratch_gcn, gcn, sage, gat>.yaml S` |
| `sage_focal` | `run configs/sage.yaml S --set name=sage_focal train.loss=focal` |
| `sage_local` | `run configs/sage.yaml S --set name=sage_local data.feature_set=local` |
| `rf_all_wf*` | `walkforward configs/rf.yaml S` |
| `hgb_all_wf*`, `sage_all_wf*` | `walkforward configs/<hgb, sage>.yaml` (seed 42 only) |

Settings were picked on validation with runs that never compute test metrics, for example
`run configs/gcn.yaml --set name=tune_gcn_lr0.01 train.lr=0.01 train.epochs=300 train.patience=50
eval.use_test=false output_dir=runs/tune`. Their validation scores (seed 42):

| Model | Setting: validation PR-AUC |
|---|---|
| GCN | lr 0.003: 0.838, 0.01: 0.862, **0.03: 0.862** (0.8618 against 0.8625) |
| GraphSAGE | lr 0.003: 0.950, **0.01: 0.961**, 0.03: 0.939 |
| GAT | lr 0.003: 0.869, 0.01: 0.907, **0.03: 0.934** |
| Logistic regression | C 0.001: 0.516, 0.01: 0.506, 0.1: 0.521, **1.0: 0.579** |

The 500-tree forest check in DECISIONS.md D16 is `run configs/rf.yaml S --set name=tune_rf_500trees
model.params.n_estimators=500 eval.use_test=false output_dir=runs/tune`.

`checks/` holds the printed output of `scripts/leakage_checks.py`, `scripts/gcn_equivalence.py` and
`scripts/forest_seed_check.py`. `scripts/readme_numbers.py` rebuilds the main README table and checks the
figures quoted in its text against the run files.
