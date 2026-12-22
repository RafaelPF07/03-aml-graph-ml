# Plan

Tick boxes as you go. Milestone detail and "done when" checks are in CLAUDE.md section 8.

## M0. Environment and data (1-2 h)
- [ ] Install uv (see setup.ps1 message if missing)
- [ ] Run `.\setup.ps1`; confirm `uv run pytest` is green
- [ ] `uv run amlgraph download`
- [ ] `uv run amlgraph describe --plot reports\class_balance.png`
- [ ] Check counts: 203769 nodes, 234355 edges, 4545 illicit, 42019 licit
- [ ] LOG entry

## M1. Temporal split (2-3 h)
- [ ] Read Weber et al. section on the split and the step-43 paragraph
- [ ] Implement `step_mask`
- [ ] Implement `temporal_split` (validation of ranges, empty masks, positives in train)
- [ ] Implement `expanding_window_splits`
- [ ] Remove the xfail marker from `tests/test_splits.py`; all pass
- [ ] Two sentences in LOG: why a random split inflates scores

## M2. Metrics and thresholds (4-6 h)
- [ ] `illicit_prf` (no sklearn)
- [ ] `pr_auc` including tied scores; matches sklearn to 1e-9
- [ ] `threshold_at_fpr` with ties and the zero-budget case
- [ ] `threshold_max_f1`, `threshold_for_budget`
- [ ] `recall_at_fpr`, `alert_volume_by_step`, `evaluate`
- [ ] Remove xfail markers from `test_metrics.py`, `test_thresholds.py`

## M3. Tabular baselines (4-6 h)
- [ ] `pos_weight_from_labels`, `balanced_sample_weights`
- [ ] Run logreg, rf, hgb with all features and local features
- [ ] Run `rf_paper.yaml`; compare with 0.788 and note the gap in DECISIONS.md
- [ ] Plot F1 by step; find the post-43 drop
- [ ] Leaderboard has 5+ rows

## M4. GCN from scratch then PyG (5-7 h)
- [ ] `normalized_adjacency` on the 4-node path graph by hand first
- [ ] `ScratchGCNLayer.forward`; matches `GCNConv` in test
- [ ] `weighted_bce_with_logits`, `focal_loss_with_logits`; match torch / hand checks
- [ ] Run `scratch_gcn.yaml` and `gcn.yaml`; PR-AUC within 0.02
- [ ] Predict first, then compare GCN vs RF; log the prediction

## M5. SAGE, GAT, losses, step 43 (5-7 h)
- [ ] Run `sage.yaml`, `gat.yaml`
- [ ] Weighted BCE vs focal for the best GNN
- [ ] 3 seeds for each GNN
- [ ] Walk-forward evaluation with `expanding_window_splits`
- [ ] Results table in `reports/`
- [ ] 150-word step-43 paragraph in README

## M6. Explainability (4-6 h)
- [ ] `select_alerts`, `reason_codes`, `build_alert_report`
- [ ] `test_report.py` and `test_pipeline.py` pass without xfail
- [ ] 20 alerts for RF, 20 for best GNN
- [ ] Check SHAP additivity on 5 alerts by hand
- [ ] GNNExplainer stability over 3 seeds on 3 alerts

## M7. Write-up (3-4 h)
- [ ] README table and 3 figures
- [ ] 3 example alerts in `reports/alerts_example/`
- [ ] Fresh clone check: `setup.ps1` then smoke config
- [ ] CV bullet with real numbers
- [ ] Practise the 14 interview questions out loud
