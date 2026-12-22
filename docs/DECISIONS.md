# Decisions

Format: date, decision, why, what would change it. Add a new entry whenever you choose
something non-obvious.

## D1. Load the CSVs ourselves instead of using PyG's EllipticBitcoinDataset (2026-10-21)
PyG's class downloads and loads the data, but it hard-codes the split at step 35, uses label 2
for unknown, and needs torch. Our loader keeps torch optional, keeps the split in
`splits.py` (Rafael's core), and uses -1 for unknown. The raw files are the same ones PyG
downloads from data.pyg.org. Revisit if the loader gets in the way; the PyG class is useful as
a cross-check of node and edge counts.

## D2. Default split is train 1-30, validation 31-34, test 35-49 (2026-10-21)
Weber et al. train on 1-34 and test on 35-49 with no validation block. A threshold must be
chosen on data that is not the test set, so the last four pre-test steps become validation.
Cost: slightly less training data than the paper, so numbers will differ. Validation sits
directly before test so it is the closest in time. Step 43 is inside test, which is the point.

## D3. Add reverse edges for GNNs by default (2026-10-21)
The GCN normalisation `D^-1/2 (A+I) D^-1/2` assumes a symmetric adjacency. Elliptic is
directed. Making the graph undirected is the simple fix and what PyG tutorials do. Cost: the
model cannot tell inflow from outflow. A directed variant is a stretch goal. Config flag:
`data.undirected`.

## D4. Full-batch training, no neighbour sampling (2026-10-21)
204k nodes x 165 features is about 135 MB, and edges are few (234k), so full-batch training
fits on a laptop CPU. It keeps the scratch GCN simple. Revisit if Elliptic++ is added.

## D5. Core stubs raise NotImplementedError and tests use xfail(raises=NotImplementedError) (2026-10-21)
The suite is green out of the box, while a wrong implementation still fails loudly because
xfail only absorbs NotImplementedError. All core tests were checked against throwaway
reference implementations before shipping.

## D6. CPU-only torch from the PyTorch CPU index (2026-10-21)
No GPU is needed for this dataset. The CPU wheel avoids multi-GB CUDA downloads on Linux and
works on Windows. torch and PyG are in the optional `graph` extra, so the base install and
most tests do not need them.

## D7. Claude wrote the core modules, at Rafael's request (2026-12-22)
CLAUDE.md section 3 reserves the core modules for Rafael. In the session of 2026-12-22 they
chose "Write it all, plus study notes", so Claude implemented `splits.py`, `thresholds.py`,
`metrics.py`, `losses.py`, `models/gcn_scratch.py` and the logic half of `explain/report.py`.
Cost: Rafael has not yet practised writing them. `docs/STUDY_NOTES.md` explains each function
and sets re-implementation exercises against the existing tests. Until those are done, the
project should not be described as hand-written by Rafael.

## D8. GNNs train on a graph cut off at the end of validation (2026-12-22)
The scaffold trained on the full graph, test-period nodes included (features, never labels).
Elliptic has 0 edges between time steps, so that did not leak, but it relied on an argument.
Now the training graph has no test-period nodes. `test_test_period_cannot_influence_training`
scrambles all test-period features and labels and checks that earlier scores do not move. Side
benefit: about a third fewer nodes per epoch. Scoring still uses the full graph.

## D9. Compute cuts for the GNNs (2026-12-22)
The configs planned 1000 epochs with patience 100. On this CPU one epoch takes 1-3 s, so the cap
is 400 with patience 50 (tuning runs: 300 and 50). Early stopping ended every final run before 400
except `sage_focal` seed 43 (best epoch 383, so it hit the cap). In tuning, GCN and GraphSAGE at
0.003 were still improving at 300, which counts against low rates.
Only the learning rate was tuned, on one seed (42), from 0.003 / 0.01 / 0.03. Hidden size, dropout,
layers, weight decay and focal alpha/gamma were not tuned. GCN and GAT picked 0.03, the edge of
the grid, so a higher rate might do better. More tuning could narrow the gap to the trees; the
results show these GNNs under this budget, not the best a GNN can do.

## D10. How choices were made without the test set (2026-12-22)
Rule: highest validation PR-AUC wins. Tuning runs set `eval.use_test=false`, which stops the
pipeline before any test metric is computed or saved. Selected this way: GNN learning rates;
logistic regression C (0.001-1.0 tried, 1.0 kept, also a grid edge); GraphSAGE as best GNN;
weighted BCE over focal for GraphSAGE. Forest settings are the paper's and boosting settings are
the scaffold's; neither was tuned. One caveat: the C = 1.0 logistic run on test finished before the
C grid was run. The rule kept 1.0 anyway, so the test result changed nothing.

## D11. `sage.yaml` now uses weighted BCE (2026-12-22)
The scaffold gave GraphSAGE focal loss and the other GNNs weighted BCE, so an architecture
comparison would also have been a loss comparison. All GNNs now use weighted BCE. Focal is a
separate run (`sage_focal`).

## D12. Paper replication: 0.806 against the published 0.788 (2026-12-22)
`rf_paper_refit.yaml` copies the paper's training range (steps 1-34) and 0.5 cut-off: illicit F1
0.806 +/- 0.003 over 3 seeds. `rf_paper.yaml` trains on steps 1-30 only: 0.684 +/- 0.050. So the
four extra training steps matter a lot, mostly through precision (0.910 against 0.652): recall is
the same (0.72). The remaining +0.018 has not been explained. Likely candidates are the
scikit-learn version and settings the paper does not state. Refitting is only allowed with a
threshold fixed in advance, and the config rejects anything else.

## D13. Scratch GCN and PyG GCN do not agree within 0.02 in ordinary runs (2026-12-22)
CLAUDE.md M4 asks for test PR-AUC within 0.02 at the same seed. Seed 42 gives 0.557 (scratch) and
0.491 (PyG), so that check fails as written. The cause is the setup: with the same seed the two
libraries still draw different starting weights, and GCN results here move by 0.05 between seeds.
Evidence that the layer is right: forward output matches `GCNConv` to 1e-5; 20 training steps from
copied weights stay within 1e-3 (tests). On the full data from copied weights
(`scripts/gcn_equivalence.py`) the first loss is equal to 6 decimals and test PR-AUC is 0.473
against 0.488, inside 0.02. But the two runs still drift apart: rounding differences grow over
190 epochs and some single nodes end with very different scores. That is a warning
about trusting any one node's GNN score.

## D14. Neighbour reason codes cannot fire on test alerts (2026-12-22)
Labels after step 34 are hidden from reports, and no edge crosses time steps, so every neighbour of
a test alert is "unknown". `KNOWN_ILLICIT_NEIGHBOUR` and `ILLICIT_WITHIN_2_HOPS` are therefore
always absent. Showing test labels would fill them in, and would leak. Left as is and documented.
It would change if analyst labels arrived within the same time step.

## D15. Queue order when scores tie (2026-12-22)
The forest gives many transactions a score of exactly 1.0, and ties break by node index, which
follows time. So the
top 20 alerts of the seed-42 run all come from step 35. That is a tie-break, not a ranking.
The boosting runs have no score of exactly 1.0. A real queue would work per time step, or break ties by a second
model.

## D16. Why the forest's validation F1 and threshold vary by seed (2026-12-22)
Validation F1 is 0.955 / 0.918 / 0.776 and the threshold 0.50 / 0.52 / 0.58 for seeds 42 / 43 / 44,
while test PR-AUC stays at 0.765-0.767. `scripts/forest_seed_check.py` shows the cause. A block of
130 illicit validation transactions (84 in step 32, 45 in step 31) gets nearly the same score
from every forest, about half the votes: mean 0.554, 0.555 and 0.432. The 1% FPR rule lets 24 of 2,481
licit nodes through, so the threshold sits just above the 25th highest licit score. With seeds 42 and 43 most
of the block is above it; with seed 44 nearly all of it is below. One small shift moves 130 of
508 illicit nodes at once.
Test of the explanation, on validation only: 500 trees instead of 50 average out more vote noise. The
thresholds then agree (0.492 / 0.498 / 0.502) and F1 is 0.956 / 0.956 / 0.909, so the spread shrinks
but seed 44 still loses part of the block. The headline keeps 50 trees, the paper's setting fixed
in advance. Changing it after seeing test results would be a new experiment.
Test results are reported for all three seeds, with the spread. No seed was dropped.

## D17. `BORDERLINE_SCORE` can fire on a score of 1.000 (2026-12-22)
The margin is a fixed 0.05. GraphSAGE seed 44 has a threshold of 0.952, so every alert is "borderline",
even the top one. The rule follows the specification in `report.py`. A margin relative to
`1 - threshold`, or in log-odds, would be better. Rafael should decide; the tests fix the current rule.
