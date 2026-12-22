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
