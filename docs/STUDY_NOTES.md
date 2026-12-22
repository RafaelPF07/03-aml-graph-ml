# Study notes

Claude wrote the core modules (DECISIONS.md D7). These notes are for Rafael: enough to explain
every core function in an interview, then exercises to rewrite them from memory. Read a section,
close the file, say it out loud, then do the exercise.

Symbols: illicit = positive class = 1, licit = 0, unknown = -1. An alert is `score >= threshold`.

## 1. `splits.py`: who is allowed to see what

### `step_mask(time_step, steps)`
- **What:** a True/False value per node, True when its step is inside the range, both ends included.
- **Why this way:** a boolean mask indexes every array (features, labels, scores) the same way, so
  node `i` stays node `i` everywhere.
- **Worked:** steps `[1,2,3,4,5]` with range `(2,4)` gives `[F,T,T,T,F]`.
- **Follow-up:** "Why `&` and not `and`?" `and` asks for one truth value of a whole array and
  raises; `&` works element by element. The brackets matter because `&` binds tighter than `>=`.

### `temporal_split(...)`
- **What:** three masks (train 1-30, validation 31-34, test 35-49), labelled nodes only.
- **Why this way:** it refuses ranges that overlap, empty splits, and a training set with no
  illicit node, because each of those gives a plausible-looking but meaningless score.
- **Worked:** on Elliptic it gives 26,905 train (2,954 illicit), 2,989 validation (508 illicit),
  16,670 test (1,083 illicit). Total 46,564 = 4,545 + 42,019, so every labelled node is used once.
- **Follow-up:** "Why does validation sit right before test?" The threshold is set there. Behaviour
  drifts, so the latest known period is the best available stand-in for the next one. It is still
  not a perfect stand-in: 17% of labelled validation nodes are illicit against 6.5% in test.

### `expanding_window_splits(...)`
- **What:** walk-forward folds. Train on 1..k, validate on the next 4 steps, test on the next 5,
  then move k forward by 5.
- **Why this way:** stride equals test length, so the test blocks tile steps 25-49 with no overlap
  and each step is scored once.
- **Worked:** k = 20, 25, 30, 35, 40. The last fold is train 1-40, validation 41-44, test 45-49. For
  k = 45 the test block would end at 54, so the loop stops.
- **Follow-up:** "Expanding or rolling window?" Expanding keeps all history, which helps when
  illicit examples are scarce. Rolling forgets old behaviour faster, which helps after a regime
  break. Only the expanding version was run here.

## 2. `thresholds.py`: from scores to alerts

### `counts_at_cutoffs(y_true, scores)`
- **What:** for each distinct score, highest first: how many illicit (TP) and licit (FP) nodes are
  alerted if the threshold is that score. PR-AUC and max-F1 are both built on it.
- **Why this way:** one sort plus a cumulative sum is O(n log n). Testing each threshold separately
  is O(n^2). Only the last row of each block of equal scores is kept, because a threshold cannot
  separate two nodes with the same score.
- **Worked:** `y=[1,0,1,0,0]`, `s=[.9,.9,.6,.4,.4]` gives cut-offs `[.9,.6,.4]`, TP `[1,2,2]`,
  FP `[1,1,3]`.
- **Follow-up:** "What goes wrong if you ignore ties?" The answer depends on the arbitrary order of
  equal scores. A 50-tree forest whose trees are fully grown gives scores in steps of 0.02, so
  ties are everywhere.

### `threshold_at_fpr(y_true, scores, max_fpr)`
- **What:** the lowest threshold whose false-positive rate is within budget. Lowest means most
  recall for that budget.
- **Why this way:** with n licit nodes, at most `k = floor(max_fpr * n)` may be alerted. So the
  (k+1)-th highest licit score must stay below the threshold. `np.nextafter` returns the very next
  float above it: any illicit node scoring higher is still caught.
- **Worked:** 10 licit nodes score `.9, .9` and eight times `.1`; illicit nodes score `.9` and `.5`.
  Budget 0.1: k = 1, the 2nd highest licit score is .9, so t is just above .9. FPR 0, recall 0: the
  tie at .9 costs everything. Budget 0.2: k = 2, the 3rd highest is .1, so t is just above .1. FPR
  0.2, recall 1.0.
- **Follow-up:** "Why the `+ 1e-9`?" `0.29 * 100` is `28.999999999999996` in floating point, and
  floor would lose one allowed alert. There is a test for it.

### `threshold_max_f1(y_true, scores)`
- **What:** the observed score with the best F1.
- **Why this way:** the alert set only changes at observed scores. `F1 = 2TP / (alerts + n_pos)`
  avoids dividing by a precision that may be undefined.
- **Worked:** same five nodes as above, n_pos = 2. At .9: 2/(2+2) = .5. At .6: 4/(3+2) = .8. At .4:
  4/(5+2) = .571. Answer: .6.
- **Follow-up:** "Why not use this for the headline?" F1 weighs a missed case and a false alert in
  a fixed way that no compliance team chose. An FPR budget maps to analyst workload.

### `threshold_for_budget(scores, budget)`
- **What:** a threshold that raises at most `budget` alerts.
- **Why this way:** in 0-based order, `s[budget]` is the first score that must not be alerted; step
  just above it. A tie at the edge drops the whole tied block, so capacity is never exceeded.
- **Worked:** `[.9,.8,.8,.8,.1]`, budget 2: `s[2] = .8`, threshold just above .8, one alert.
- **Follow-up:** "Why does this need no labels?" It only counts alerts, so it can run live on
  unlabelled traffic. An FPR threshold needs known licit examples.

## 3. `metrics.py`: how good are the alerts

### `illicit_prf(y_true, y_pred)`
- **What:** precision, recall, F1 for the illicit class.
- **Why this way:** true negatives appear in none of the three, so 90%+ licit nodes cannot flatter
  the score. 0/0 is defined as 0.
- **Worked:** TP 3, FP 1, FN 2. Precision 3/4 = .75, recall 3/5 = .6, F1 = 6/(6+1+2) = .667.
- **Follow-up:** "Why a harmonic mean?" It is dragged to the lower value. Precision 1.0 and recall
  0.01 average to 0.505 but have F1 0.02.

### `pr_auc(y_true, scores)`
- **What:** average precision, `sum_k (R_k - R_{k-1}) * P_k`.
- **Why this way:** steps, no straight lines between points: linear interpolation in PR space is
  too optimistic. Matches sklearn to 1e-9, including heavy ties.
- **Worked:** the five nodes above. Precision at the cut-offs: 1/2, 2/3, 2/5. Recall gains: 1/2, 1/2,
  0. Sum = .25 + .333 + 0 = .583.
- **Follow-up:** "What does a random model score?" About the illicit share. That is 0.065 on this
  test set, not 0.5, and it differs before and after step 43, so PR-AUC values from
  periods with different illicit shares are not directly comparable.

### `recall_at_fpr(y_true, scores, max_fpr)`
- **What:** recall at the best threshold for that budget, chosen on the same data (oracle).
- **Why this way:** it separates ranking quality from threshold transfer. Honest recall is
  `recall` in the summary, at the validation threshold.
- **Follow-up:** "Can honest recall beat the oracle?" Yes, if the frozen threshold lets through more
  than 1% FPR on test. Always read honest recall next to the realised FPR.

### `alert_volume_by_step(...)`
- **What:** one row per time step with alerts, true alerts, precision, recall, F1.
- **Why this way:** an average over 15 steps hides a collapse in the last seven.
- **Worked:** step 35 with `y=[1,0,0]`, `pred=[1,1,0]`: 2 alerts, 1 true, precision .5, recall 1.
- **Follow-up:** "What is missing from this count?" Unknown nodes. They are most of the traffic, so
  the pipeline also logs alerts per step over all nodes.

### `evaluate(...)`
- **What:** all of the above for one split at a threshold passed in from outside.
- **Why this way:** it cannot choose a threshold, so it cannot leak one. It rejects labels of -1. It
  reports PR-AUC on both sides of step 43 as well as F1: if F1 falls and PR-AUC holds, the
  threshold is stale; if both fall, the ranking itself broke.
- **Follow-up:** "Why is F1 before/after computed on pooled nodes, not averaged over steps?" Steps
  45 and 46 have 5 and 2 labelled illicit nodes. One hit would swing a per-step average.

## 4. `losses.py`: making a rare class count

### `pos_weight_from_labels(y)`
- **What:** licit count / illicit count, from training labels only.
- **Worked:** 23,951 / 2,954 = 8.11. Each illicit node counts about eight times, so both classes
  carry the same total weight.
- **Follow-up:** "Why is using all labels leakage?" The illicit share in future periods is unknown
  at training time.

### `balanced_sample_weights(y)`
- **What:** the sklearn version, `n / (2 * n_c)` per sample.
- **Worked:** 9 licit and 3 illicit: weights 12/18 = .667 and 12/6 = 2. Both classes sum to 6.
- **Follow-up:** "How does it relate to pos_weight?" The ratio is the same (2 / .667 = 3 = 9/3). Only
  the overall scale differs.

### `weighted_bce_with_logits(z, y, w)`
- **What:** `-[w y log p + (1-y) log(1-p)]` with `p = sigmoid(z)`.
- **Why this way:** written with `logsigmoid(z)` and `logsigmoid(-z)`. At z = 100, `sigmoid` rounds
  to exactly 1.0, so `log(1-p)` is -inf. `logsigmoid(-100)` is -100, which is correct.
- **Worked:** z = 0, y = 1, w = 3: `3 * ln 2 = 2.079`. Unweighted: 0.693.
- **Follow-up:** "What does the weight do to a score of 0.5?" It stops meaning 50%. With weight w the
  model's odds are inflated by about w, which is why thresholds come from validation.

### `focal_loss_with_logits(z, y, alpha, gamma)`
- **What:** `alpha_t * (1 - p_t)^gamma * BCE`, where `p_t` is the probability given to the true class.
- **Why this way:** `BCE = -log p_t`, so `p_t = exp(-BCE)`. One stable quantity, no separate sigmoid.
- **Worked:** gamma 2, no alpha. Easy case p_t = .9: BCE .105, factor .01, loss .00105. Hard case
  p_t = .1: BCE 2.303, factor .81, loss 1.865. The hard/easy ratio goes from 22 to about 1,770.
- **Follow-up:** "alpha = 0.25 gives the rare class less weight. Isn't that backwards?" It is the
  published default, tuned together with gamma = 2: focusing already suppresses the easy
  majority. Here it is a fixed setting, not one tuned on this data.

## 5. `models/gcn_scratch.py`: one graph convolution

### `normalized_adjacency(edge_index, n)`
- **What:** `A_hat = D^-1/2 (A + I) D^-1/2` as a sparse matrix.
- **Why this way:** the self loop keeps a node's own features. Dividing by `sqrt(d_i d_j)` stops
  busy nodes dominating, keeps the matrix symmetric, and keeps eigenvalues in [-1, 1], so stacking
  layers cannot blow up the signal. Sparse because dense would need about 166 GB.
- **Worked:** path 0-1-2-3. Degrees with self loops: 2, 3, 3, 2. `A_hat[0,0] = 1/2`,
  `A_hat[0,1] = 1/sqrt(6) = .408`, `A_hat[1,2] = 1/3`, `A_hat[0,2] = 0`.
- **Follow-up:** "Do rows sum to 1?" No. Row 0 sums to .908. That would be `D^-1 (A+I)`, a plain
  average, which is not symmetric.

### `ScratchGCNLayer.forward(x, a_hat)`
- **What:** `A_hat @ (x W) + b`.
- **Why this way:** multiply by W first. 165 features become 100, so the sparse step has fewer
  columns. The result is identical because matrix multiplication is associative.
- **Worked:** if `xW = [1,0,0,0]` on the path graph, the output is `[.5, .408, 0, 0]`: the signal
  moves exactly one hop per layer. Two layers reach two hops.
- **Follow-up:** "How do you know it is right?" With weights copied across it matches PyG `GCNConv`
  to 1e-5, on the path graph and on a random graph with repeated edges.

## 6. `explain/report.py`: what the analyst reads

### `select_alerts(scores, threshold, mask, top_k)`
- **What:** node indices above the threshold, highest score first.
- **Why this way:** a stable sort breaks ties by node index, so reruns give the same queue. Unknown
  nodes are included because production scores everything.
- **Worked:** scores `[.9,.2,.95,.9]`, threshold .5: order `[2,0,3]`.
- **Follow-up:** "How would you order the queue instead?" By score times amount at risk, if amounts
  were available. Here features are anonymised.

### `reason_codes(...)`
- **What:** a fixed vocabulary in a fixed order: neighbours, fan-in/out, up to three positive
  features, then `BORDERLINE_SCORE`.
- **Why this way:** free text cannot be counted or audited. Fixed codes can.
- **Worked:** score .52, threshold .50, one known illicit node two hops away, out-degree 10:
  `ILLICIT_WITHIN_2_HOPS, HIGH_FAN_OUT, BORDERLINE_SCORE`.
- **Follow-up:** "Why do your real reports never show `KNOWN_ILLICIT_NEIGHBOUR`?" There are no edges
  between time steps, and labels after step 34 are hidden. So every neighbour of a test alert is
  unknown. The code can only fire if labels arrive within the same step. This is a property of
  the dataset, not a bug.

### `build_alert_report(...)`
- **What:** joins the id, codes and a short narrative.
- **Why this way:** each sentence is checkable against the table below it, and the last one says a
  score is not a finding. It says "flagged", never "is laundering".
- **Follow-up:** "What do the feature names mean?" Unknown: Elliptic anonymised them. An analyst
  could not act on `local_53`, which is a real limit of these reports.

## 7. Interview answers with the measured numbers

All figures are in `reports/results.md`, `reports/walkforward.md` or `reports/checks/`. "+/-" is the
standard deviation over seeds 42, 43, 44. Short names: RF = random forest, HGB = histogram gradient
boosting, SAGE = GraphSAGE.

1. **Why a temporal split?** The model will score the future. Same RF, same amounts of data:
   PR-AUC 0.766 with the temporal split, 0.970 with a random split. A random split puts
   transactions of the same period, including after step 43, on both sides. (A smaller part of the
   gap: a random test set has a higher illicit share, 9.8% against 6.5%.) Elliptic has no edges between time steps,
   so steps are clean units to cut on.
2. **Why PR-AUC and not ROC-AUC or accuracy?** Test is 6.5% illicit, so "always licit" is 93.5%
   accurate. ROC-AUC averages over false-positive rates nobody would run. The random baseline
   for PR-AUC is the base rate, and a forest trained on shuffled labels scored about 0.05.
3. **How did you pick the threshold?** Lowest one with FPR <= 1% on steps 31-34, then frozen. On
   test the realised FPR was 1.98% for HGB, 1.28% for RF, 1.04% for SAGE. So the 1% promise did not
   hold for HGB. Honest recall 73.9% (at 1.98% FPR), oracle recall 73.3% (at 1%). Say both.
4. **Derive A_hat.** Start with A. Add I so a node keeps its own features. Row sums give D. Divide
   entry (i,j) by sqrt(d_i d_j): symmetric, eigenvalues in [-1, 1], busy nodes do not dominate. It
   assumes undirected edges, so the loader adds reverse edges and the model loses the difference
   between money in and money out.
5. **Why did trees beat the GNNs?** By a lot: HGB 0.802, RF 0.766, SAGE 0.621 +/- 0.016, GAT 0.530
   +/- 0.047, GCN 0.464 +/- 0.052 (PR-AUC). Measured: the aggregated columns already hold
   neighbour information, but they add only 0.016 for RF. On local features alone, where a GNN
   should help most, SAGE has 0.557 and RF 0.750. So the graph is not the missing piece here.
   Plausible but not tested: trees cope better with heavy-tailed features, and averaging over
   mostly unlabelled neighbours blurs a rare signal. Also be fair: only the GNN learning rate was tuned.
   SAGE beats GCN, which fits the idea that keeping a node's own features separate matters.
6. **What happened at step 43?** RF F1 fell from 0.874 (steps 35-42) to 0.021 (43-49). It found 3 of
   169 illicit transactions. PR-AUC after 43 is 0.033, about the base rate of 2.5%, so the
   ranking failed, not just the threshold. Retraining on steps 1-40 did not fix steps 45-49 (RF F1
   0.037, HGB 0.206, SAGE 0.029). But that fold trains on nothing after the shutdown, so whether new labels
   would fix it is untested. In production: watch alert precision and volume per step, get
   analyst labels back fast, retrain on recent data.
7. **Weighted BCE or focal?** Weighted BCE scales up the illicit class. Focal shrinks the loss on easy
   cases. SAGE test PR-AUC: 0.621 +/- 0.016 against 0.638 +/- 0.022. That gap is within
   the spread of three seeds, so no winner. Validation preferred weighted BCE (0.959 against 0.944).
8. **How do you know SHAP is right?** For all 20 RF alerts, base value plus SHAP values equals the
   predicted probability; the largest error is about 2e-15. That proves the sum adds up, not that
   the reasons are true: it explains the model, and correlated features share credit. No perturbation check
   was run.
9. **What is in an alert report?** Score against threshold, reason codes, top features, neighbours with
   only labels known by step 34, disclaimer. Weak points to admit: feature names are
   anonymous, and neighbour codes never fire (section 6).
10. **Does your GNN see test data?** Not in training: the training graph has no nodes after step 34, and a
    test scrambles the test period and checks nothing earlier changes. When scoring, it sees the
    test-period features of the same step, as it would live. One quirk: Elliptic standardised the
    features over all 49 steps before publishing. Rescaling by training statistics undoes that
    for each column, and trees ignore scale.
11. **What would a bank need first?** Independent validation, drift monitoring (step 43 shows why),
    thresholds tied to analyst capacity, human review, readable features, fallback rules. Workload:
    RF raises about 65 alerts per step on labelled nodes but 462 on all nodes. Most alerts
    are on transactions with no label, so true precision is unknown.
12. **100x bigger graph?** Neighbour sampling in mini-batches, precomputed neighbour features, score
    each time step on its own (steps are not connected). Full-batch took 1-3 s per epoch here.
13. **How good are the labels?** They come from Elliptic's own attribution. "Licit" means a known licit
    service. 77% are unknown, some surely illicit. Steps 45 and 46 have 5 and 2 illicit labels, so
    per-step scores there mean little.
14. **Your RF differs from 0.788. Why?** Trained on steps 1-34 like the paper: F1 0.806 +/- 0.003.
    Trained on 1-30 with the same 0.5 cut-off: 0.684 +/- 0.050. Holding out four steps costs
    precision (0.910 to 0.652), not recall. The last 0.018 above the paper is unexplained.

Three harder questions:

- **"Validation PR-AUC was 0.99 and test 0.80. Did you leak?"** Shuffled labels fall to the base rate
  and no test row repeats a training row, so no leak was found in the pipeline. Steps 31-34 are easy:
  67% of their illicit nodes sit in step 32, where RF scores 0.986. Before step 43 the test scores
  are also high (HGB 0.919). The fall is mostly the shutdown. The cost: validation is too easy to
  rank models or set thresholds reliably.
- **"Your scratch GCN and PyG differ by 0.07 on seed 42. Is one wrong?"** Different starting weights.
  From copied weights the outputs match, and full training ends 0.015 apart (0.473 and 0.488). See
  DECISIONS.md D13.
- **"Your forest's validation F1 is 0.955 with one seed and 0.776 with another. Why?"** 130 illicit
  transactions get almost the same score from every forest, about half the votes. The threshold sits
  in the same region. With seeds 42 and 43 the block scores about 0.55 and most of it is caught; with seed 44
  it scores 0.43 and is missed. Validation PR-AUC drops too (0.970,
  0.963, 0.870). Test PR-AUC barely moves (0.765 to 0.767) because test has no such block: 27 to 42
  of 1,083 illicit nodes score 0.4-0.6, against 141 to 161 of 508 on validation. Lesson: one group of similar
  transactions can dominate a small validation set, so report several seeds. See DECISIONS.md D16.

## 8. Exercises: rewrite from memory

For each one: delete the function body, write it without looking, run the tests. Commit first so
`git diff` shows your version against the original. Do not use `git stash` halfway.

| # | Function | Check with | Aim |
|---|---|---|---|
| 1 | `step_mask`, `temporal_split` | `uv run pytest tests\test_splits.py -q` | 20 min |
| 2 | `expanding_window_splits` | same file | 15 min |
| 3 | `illicit_prf` | `uv run pytest tests\test_metrics.py -q` | 10 min |
| 4 | `counts_at_cutoffs`, then `pr_auc` | same file | 30 min |
| 5 | `threshold_at_fpr`, on paper with a tie first | `uv run pytest tests\test_thresholds.py -q` | 30 min |
| 6 | `threshold_max_f1`, `threshold_for_budget` | same file | 20 min |
| 7 | `weighted_bce_with_logits`, `focal_loss_with_logits` | `uv run pytest tests\test_losses.py -q` | 25 min |
| 8 | `normalized_adjacency`, after doing the 4-node path by hand | `uv run pytest tests\test_gcn_scratch.py -q` | 30 min |
| 9 | `ScratchGCNLayer.forward` | same file | 5 min |
| 10 | `select_alerts`, `reason_codes` | `uv run pytest tests\test_report.py -q` | 20 min |

Without code:

- Work out PR-AUC for `y=[1,1,0,0]`, `s=[.9,.3,.3,.1]`. (Answer: .5 x 1 + .5 x 2/3 = .833.)
- 250 licit validation nodes, budget 1%. How many false alerts are allowed? (2, since floor(2.5) = 2.)
- Predict before running: does dropping `agg_*` hurt RF or SAGE more? Then look at `rf_local` and
  `sage_local`.

Open experiments (each needs its own walk-forward run, not the main test set): train on steps after
43 and test on 47-49; a rolling window instead of an expanding one; separate GNN weights for
incoming and outgoing edges; tune GNN hidden size and dropout on validation.

## 9. CV bullet (draft)

Use "built" only for what you can rebuild. Finish the exercises in section 8 first, and be ready to
say that AI wrote the first version.

> Anti-money-laundering detector on the Elliptic Bitcoin graph (204k transactions): compared tree
> models with GNNs (GCN written from scratch in PyTorch, GraphSAGE, GAT) under a strict temporal split. Best
> model reached 0.80 illicit-class PR-AUC and 73% recall at 1% FPR, against 0.62 PR-AUC for the best GNN;
> traced an 80-point F1 drop to the step-43 dark market shutdown; SHAP and GNNExplainer alert
> reports.

Where the numbers come from: gradient boosting (`hgb_all`), chosen on validation. The 73% is the oracle
figure (threshold set on test). With the validation threshold it is 74% recall at a realised 2.0%
FPR. The F1 drop is 0.847 to 0.044.
