# Plan

Status 2026-12-22: Claude did the ticked work (DECISIONS.md D7). Open boxes say what is missing.
Tick boxes as you go. Milestone detail and "done when" checks are in CLAUDE.md section 8.

## M0. Environment and data (1-2 h)
- [x] Install uv (see setup.ps1 message if missing)
- [x] Run `.\setup.ps1`; confirm `uv run pytest` is green
- [x] `uv run amlgraph download`
- [x] `uv run amlgraph describe --plot reports\class_balance.png`
- [x] Check counts: 203769 nodes, 234355 edges, 4545 illicit, 42019 licit
- [x] LOG entry

## M1. Temporal split (2-3 h)
- [ ] Read Weber et al. section on the split and the step-43 paragraph (Rafael)
- [x] Implement `step_mask`
- [x] Implement `temporal_split` (validation of ranges, empty masks, positives in train)
- [x] Implement `expanding_window_splits`
- [x] Remove the xfail marker from `tests/test_splits.py`; all pass
- [x] Two sentences in LOG: why a random split inflates scores

## M2. Metrics and thresholds (4-6 h)
- [x] `illicit_prf` (no sklearn)
- [x] `pr_auc` including tied scores; matches sklearn to 1e-9
- [x] `threshold_at_fpr` with ties and the zero-budget case
- [x] `threshold_max_f1`, `threshold_for_budget`
- [x] `recall_at_fpr`, `alert_volume_by_step`, `evaluate`
- [x] Remove xfail markers from `test_metrics.py`, `test_thresholds.py`

## M3. Tabular baselines (4-6 h)
- [x] `pos_weight_from_labels`, `balanced_sample_weights`
- [x] Run logreg, rf, hgb with all features and local features
- [x] Run `rf_paper.yaml`; compare with 0.788 and note the gap in DECISIONS.md
- [x] Plot F1 by step; find the post-43 drop
- [x] Leaderboard has 5+ rows

## M4. GCN from scratch then PyG (5-7 h)
- [ ] `normalized_adjacency` on the 4-node path graph by hand first (Rafael; worked answer in STUDY_NOTES.md section 5)
- [x] `ScratchGCNLayer.forward`; matches `GCNConv` in test
- [x] `weighted_bce_with_logits`, `focal_loss_with_logits`; match torch / hand checks
- [ ] Run `scratch_gcn.yaml` and `gcn.yaml`; PR-AUC within 0.02 (both ran; NOT within 0.02 at the same
      seed: 0.557 and 0.491. Within 0.02 only from identical starting weights, see D13)
- [ ] Predict first, then compare GCN vs RF; log the prediction (no prediction was made)

## M5. SAGE, GAT, losses, step 43 (5-7 h)
- [x] Run `sage.yaml`, `gat.yaml`
- [x] Weighted BCE vs focal for the best GNN
- [x] 3 seeds for each GNN
- [x] Walk-forward evaluation with `expanding_window_splits`
- [x] Results table in `reports/`
- [x] 150-word step-43 paragraph in README

## M6. Explainability (4-6 h)
- [x] `select_alerts`, `reason_codes`, `build_alert_report`
- [x] `test_report.py` and `test_pipeline.py` pass without xfail
- [x] 20 alerts for RF, 20 for best GNN
- [x] Check SHAP additivity on 5 alerts by hand (done in code on all 20 alerts instead)
- [x] GNNExplainer stability over 3 seeds on 3 alerts

## M7. Write-up (3-4 h)
- [x] README table and 3 figures
- [x] 3 example alerts (kept private: they quote dataset values)
- [x] Fresh clone check: `setup.ps1` then smoke config (same PC, 2026-12-22)
- [x] CV bullet with real numbers (draft in STUDY_NOTES.md section 9)
- [ ] Practise the 14 interview questions out loud (Rafael; answers in STUDY_NOTES.md section 7)
