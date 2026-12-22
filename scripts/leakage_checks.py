"""Sanity checks for leakage and dataset quirks. Prints aggregates only, never per-node values.

uv run python scripts/leakage_checks.py

1. Structure: edges across time steps, feature standardisation, duplicate rows across the split.
2. Shuffled labels: a forest trained on permuted labels must fall to the illicit base rate.
3. Random split: the same forest scored with a random split of the same sizes (what NOT to do).
4. Validation and test PR-AUC per time step, to see where scores are easy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from amlgraph.data import EllipticGraph, load_graph
from amlgraph.metrics import pr_auc
from amlgraph.models.tabular import build_tabular_model, fit_tabular, predict_scores
from amlgraph.splits import temporal_split

SEEDS = (42, 43, 44)


def forest_ap(
    g: EllipticGraph, y_train: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int
) -> float:
    model = build_tabular_model("random_forest", seed=seed)
    fit_tabular(model, g.x[train], y_train)
    return pr_auc(g.y[test], predict_scores(model, g.x[test]))


def main() -> None:
    g = load_graph(Path("data/raw/elliptic"))
    s = temporal_split(g.time_step, g.y)

    src, dst = g.time_step[g.edge_index]
    print("edges across time steps:", int((src != dst).sum()))
    mean, std = g.x.mean(0, dtype=np.float64), g.x.std(0, dtype=np.float64)
    print(
        f"over ALL steps: max |feature mean| {abs(mean).max():.1e}, std {std.min():.4f}..{std.max():.4f}"
    )
    early = g.x[g.time_step <= 30].mean(0, dtype=np.float64)
    print(f"over steps 1-30: max |feature mean| {abs(early).max():.3f}")
    seen = {row.tobytes() for row in g.x[s.train | s.val]}
    print("test rows identical to a train/val row:", sum(r.tobytes() in seen for r in g.x[s.test]))

    print(f"base rate: val {g.y[s.val].mean():.4f}, test {g.y[s.test].mean():.4f}")
    labelled = np.flatnonzero(g.y >= 0)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        real = forest_ap(g, g.y[s.train], s.train, s.test, seed)
        fake = forest_ap(g, rng.permutation(g.y[s.train]), s.train, s.test, seed)
        order = rng.permutation(labelled)
        n_test = int(s.test.sum())
        test, train = order[:n_test], order[n_test : n_test + int(s.train.sum())]
        rand = forest_ap(g, g.y[train], train, test, seed)
        print(
            f"seed {seed} test PR-AUC: temporal {real:.4f}, shuffled {fake:.4f}, random split {rand:.4f}"
        )

    model = build_tabular_model("random_forest", seed=SEEDS[0])
    fit_tabular(model, g.x[s.train], g.y[s.train])
    for step in range(31, 50):
        m = (g.time_step == step) & (g.y >= 0)
        ap = pr_auc(g.y[m], predict_scores(model, g.x[m]))
        print(
            f"step {step}: PR-AUC {ap:.3f}, base rate {g.y[m].mean():.3f}, illicit {int(g.y[m].sum())}"
        )


if __name__ == "__main__":
    main()
