# data/

Nothing here is committed except this file and `.gitkeep` markers.

- `raw/elliptic/`  the three Elliptic CSVs: `elliptic_txs_features.csv`,
  `elliptic_txs_edgelist.csv`, `elliptic_txs_classes.csv`. Get them with
  `uv run amlgraph download` (PyG mirror) or from Kaggle `ellipticco/elliptic-data-set`.
- `raw/synthetic/`  optional fake data from `uv run amlgraph synth`.
- `processed/`  caches, if you ever add them.
- `private/`  leave empty. Claude Code is denied access to this folder.

Licence: the Elliptic data set is CC BY-NC-ND 4.0. Research and portfolio use only, cite
Elliptic and Weber et al. (2019), and never redistribute the data or modified copies.
