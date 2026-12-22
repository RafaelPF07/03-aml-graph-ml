"""Why do the forest's validation F1 and threshold move so much between seeds?

uv run amlgraph run configs/rf.yaml --seeds 42 43 44
uv run python scripts/forest_seed_check.py

Reads the saved runs and the data. Prints counts only, never per-transaction values.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from amlgraph.data import load_graph
from amlgraph.summary import load_runs


def main() -> None:
    runs_dir = Path("runs")
    runs = load_runs(runs_dir)
    scores = {}
    for _, run in runs[runs["name"] == "rf_all"].sort_values("seed").iterrows():
        s = pd.read_csv(runs_dir / run["run_dir"] / "scores.csv")
        val = s[s["split"] == "val"].set_index("node")
        m = json.loads((runs_dir / run["run_dir"] / "metrics.json").read_text(encoding="utf-8"))
        scores[run["seed"]] = val["score"]
        top_licit = val.loc[val["y"] == 0, "score"].nlargest(25)
        print(
            f"seed {run['seed']}: threshold {m['threshold']:.2f}, val F1 {m['val_f1']:.3f}, "
            f"recall {m['val_recall']:.3f}, 25th highest licit score {top_licit.iloc[-1]:.2f}"
        )
        illicit = val.loc[val["y"] == 1, "score"]
        bins = np.linspace(0, 1, 11)
        print(f"  illicit per 0.1 score band: {np.histogram(illicit, bins)[0].tolist()}")
    df = pd.DataFrame(scores).join(val[["y", "time_step"]])

    # the block: illicit nodes scored 0.4-0.6 by every seed
    per_seed = df[list(scores)]
    block = df[(df["y"] == 1) & (per_seed >= 0.395).all(axis=1) & (per_seed <= 0.605).all(axis=1)]
    print(f"block of illicit nodes scored 0.4-0.6 by every seed: {len(block)}")
    print(f"  steps: {block['time_step'].value_counts().to_dict()}")
    print(f"  mean score by seed: {block[list(scores)].mean().round(3).to_dict()}")
    print(f"  std of score inside the block: {block[list(scores)].std().round(3).to_dict()}")

    g = load_graph("data/raw/elliptic")
    everyone = g.x[df.index[df["y"] == 1]].std(axis=0)
    ratio = g.x[block.index].std(axis=0) / np.maximum(everyone, 1e-9)
    print(
        f"  feature spread in the block / among all validation illicit: median {np.median(ratio):.3f}"
    )


if __name__ == "__main__":
    main()
