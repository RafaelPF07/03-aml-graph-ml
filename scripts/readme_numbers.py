"""Write the README results table from the saved runs and check every figure quoted in the text.

uv run python scripts/readme_numbers.py           # check only, exit code 1 on a mismatch
uv run python scripts/readme_numbers.py --write   # also rewrite the table

Needs the files written by ``uv run amlgraph summarise`` and by the scripts in reports/checks/.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

README = Path("README.md")
START, END = "<!-- results:start (written by scripts/readme_numbers.py) -->", "<!-- results:end -->"
MODELS = {
    "hgb_all": "Gradient boosting",
    "rf_all": "Random forest",
    "sage_all": "GraphSAGE",
    "gat_all": "GAT",
    "scratch_gcn_all": "GCN (from scratch)",
    "gcn_all": "GCN (PyG)",
    "logreg_all": "Logistic regression",
}

runs = pd.read_csv("reports/results_runs.csv")
folds = pd.read_csv("reports/walkforward_runs.csv")
leakage = Path("reports/checks/leakage_checks.txt").read_text(encoding="utf-8")
gcn = Path("reports/checks/gcn_equivalence.txt").read_text(encoding="utf-8")
forest = Path("reports/checks/forest_seed_check.txt").read_text(encoding="utf-8")


def pm(name: str, metric: str, digits: int = 3) -> str:
    """Mean over seeds, with the spread when the seeds differ."""
    v = runs.loc[runs["name"] == name, metric]
    text = f"{v.mean():.{digits}f}"
    return text if len(v) < 2 or v.std() < 1e-9 else f"{text} ± {v.std():.{digits}f}"


def mean(name: str, metric: str, table: pd.DataFrame = runs) -> float:
    return float(table.loc[table["name"] == name, metric].mean())


def build_table() -> str:
    lines = [
        "| Model (all features) | PR-AUC | Recall at val threshold | Realised FPR | F1 | "
        "F1 steps 35-42 | F1 steps 43-49 | Alerts/step, labelled (all) |",
        "|---|" + "---:|" * 7,
    ]
    for name, label in MODELS.items():
        cells = [
            label,
            pm(name, "test_pr_auc"),
            pm(name, "test_recall"),
            f"{100 * mean(name, 'test_fpr'):.2f}%",
            pm(name, "test_f1"),
            pm(name, "test_f1_pre_shutdown"),
            pm(name, "test_f1_post_shutdown"),
            f"{mean(name, 'test_alerts_per_step_mean'):.0f} "
            f"({mean(name, 'test_alerts_all_nodes_per_step'):.0f})",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def claims() -> list[str]:
    """Each string must appear in the README, whitespace aside."""
    m = mean
    steps = pd.concat(
        [
            pd.read_csv(f"runs/{d}/per_step.csv").assign(run=d)
            for d in runs.loc[runs["name"] == "rf_all", "run_dir"]
        ]
    )
    pre, post = steps[steps["time_step"] < 43], steps[steps["time_step"] >= 43]
    late_hits = post.groupby("run")["n_true_alerts"].sum().unique()
    late_illicit = int(post.groupby("run")["n_illicit"].sum().iloc[0])
    licit_late = int((post["n_labelled"] - post["n_illicit"]).sum() / steps["run"].nunique())
    assert len(late_hits) == 1
    rf = runs[runs["name"] == "rf_all"].sort_values("seed")
    f1 = [f"{v:.3f}" for v in rf["val_f1"]]
    cut = [f"{v:.2f}" for v in rf["threshold"]]
    gap = m("hgb_all", "test_pr_auc") - m("sage_all", "test_pr_auc")
    shuffled = [float(x) for x in re.findall(r"shuffled ([\d.]+)", leakage)]
    random_split = [float(x) for x in re.findall(r"random split ([\d.]+)", leakage)]
    test_pr = dict(re.findall(r"^(pyg|scratch):.*test PR-AUC ([\d.]+)", gcn, flags=re.M))
    block = re.search(r"by every seed: (\d+)", forest)
    assert block
    unlabelled = 1 - m("rf_all", "test_alerts_per_step_mean") / m(
        "rf_all", "test_alerts_all_nodes_per_step"
    )
    wf = "test_f1"
    tune = pd.read_csv("runs/tune/leaderboard.csv")
    big = [
        f"{v:.3f}" for v in tune[tune["name"] == "tune_rf_500trees"].sort_values("seed")["val_f1"]
    ]
    return [
        f"boosting {m('hgb_all', 'test_pr_auc'):.3f}, random forest {m('rf_all', 'test_pr_auc'):.3f}, "
        f"best GNN (GraphSAGE) {m('sage_all', 'test_pr_auc'):.3f}",
        f"{m('rf_all', 'test_f1_pre_shutdown'):.3f} to {m('rf_all', 'test_f1_post_shutdown'):.3f}",
        f"the realised rate was {100 * m('hgb_all', 'test_fpr'):.1f}%",
        f"about {gap:.2f} against a seed-to-seed spread of "
        f"{runs.loc[runs['name'] == 'sage_all', 'test_pr_auc'].std():.2f}",
        f"reaches illicit F1 {pm('rf_paper_refit', 'test_f1')}",
        f"drops to {pm('rf_paper', 'test_f1')}",
        f"boosting {pm('hgb_local', 'test_pr_auc')}, forest {pm('rf_local', 'test_pr_auc')}, "
        f"GraphSAGE {pm('sage_local', 'test_pr_auc')}",
        f"{pm('sage_focal', 'test_pr_auc')}, against {pm('sage_all', 'test_pr_auc')}",
        f"{float(test_pr['scratch']):.3f} (scratch) and {float(test_pr['pyg']):.3f} (PyG)",
        f"({rf['test_pr_auc'].min():.3f} to {rf['test_pr_auc'].max():.3f})",
        f"{f1[0]}, {f1[1]} and {f1[2]} for seeds 42, 43 and 44",
        f"thresholds {cut[0]}, {cut[1]} and {cut[2]}",
        f"block of {block[1]} illicit",
        f"(validation F1 {big[0]}, {big[1]} and {big[2]})",
        f"found {100 * m('rf_all', 'test_recall_pre_shutdown'):.0f}% of labelled illicit",
        f"only {late_hits[0]} of {late_illicit} in steps 43-49",
        f"{m('rf_all', 'test_pr_auc_pre_shutdown'):.3f} to "
        f"{m('rf_all', 'test_pr_auc_post_shutdown'):.3f}, close to the "
        f"{late_illicit / (late_illicit + licit_late):.3f}",
        f"from about {pre.groupby(['run', 'time_step'])['n_alerts'].sum().mean():.0f} to "
        f"{post.groupby(['run', 'time_step'])['n_alerts'].sum().mean():.0f} per step",
        f"(F1 {m('rf_all_wf45-49', wf, folds):.3f} for the forest, "
        f"{m('hgb_all_wf45-49', wf, folds):.3f} for boosting, "
        f"{m('sage_all_wf45-49', wf, folds):.3f} for GraphSAGE)",
        f"Validation PR-AUC is {m('hgb_all', 'val_pr_auc'):.2f} for boosting",
        f"shuffled labels falls to {sum(shuffled) / len(shuffled):.2f}",
        f"random split scores {sum(random_split) / len(random_split):.2f} instead of "
        f"{m('rf_all', 'test_pr_auc'):.2f}",
        f"overlap by {m('sage_all', 'explainer_mean_jaccard'):.2f} on average",
        f"About {100 * unlabelled:.0f}% of the forest's alerts",
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    text = README.read_text(encoding="utf-8")
    head, rest = text.split(START)
    old, tail = rest.split(END)
    table = f"\n{build_table()}\n"
    if parser.parse_args().write:
        README.write_text(head + START + table + END + tail, encoding="utf-8", newline="\n")
        old = table
    flat = " ".join(text.split())
    problems = [c for c in claims() if " ".join(c.split()) not in flat]
    if old != table:
        problems.append("results table is out of date (run with --write)")
    for p in problems:
        print("NOT IN README:", p)
    print(f"{len(claims()) + 1 - len(problems)} checks passed, {len(problems)} failed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
