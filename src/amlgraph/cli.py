"""PLUMBING: command-line interface.

uv run amlgraph download                      # fetch the 3 Elliptic CSVs (~150 MB unzipped)
uv run amlgraph describe                      # per-time-step class counts + plot
uv run amlgraph synth --out data/raw/synthetic  # write a tiny fake dataset in raw format
uv run amlgraph run configs/rf.yaml           # train + evaluate + explain one config
uv run amlgraph leaderboard                   # print runs/leaderboard.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from amlgraph.data import download_elliptic, load_graph
from amlgraph.synthetic import write_synthetic_raw

DEFAULT_RAW = Path("data/raw/elliptic")


def _cmd_download(args: argparse.Namespace) -> int:
    paths = download_elliptic(args.raw_dir, force=args.force)
    for p in paths:
        print(p)
    return 0


def _cmd_describe(args: argparse.Namespace) -> int:
    from amlgraph.plotting import plot_class_balance

    g = load_graph(args.raw_dir, feature_set="all")
    summary = g.summary_by_step()
    print(f"nodes={g.num_nodes} edges={g.num_edges} features={g.x.shape[1]}")
    tot = summary[["illicit", "licit", "unknown"]].sum()
    print(f"illicit={tot['illicit']} licit={tot['licit']} unknown={tot['unknown']}")
    print(summary.to_string(index=False))
    if args.plot:
        print(plot_class_balance(summary, args.plot))
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    print(
        write_synthetic_raw(args.out, seed=args.seed, n_steps=args.steps, nodes_per_step=args.nodes)
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from amlgraph.config import load_config
    from amlgraph.pipeline import run_experiment

    cfg = load_config(args.config)
    out = run_experiment(cfg)
    print(f"run dir: {out.run_dir}")
    for k, v in out.test.summary.items():
        print(f"test_{k}: {v:.4f}" if isinstance(v, float) else f"test_{k}: {v}")
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    from amlgraph.tracking import Tracker

    board = Tracker(args.runs_dir).leaderboard()
    if board.empty:
        print("no runs yet")
        return 0
    cols = [
        c
        for c in [
            "run_dir",
            "name",
            "test_pr_auc",
            "test_f1",
            "test_recall",
            "test_precision",
            "test_f1_pre_shutdown",
            "test_f1_post_shutdown",
        ]
        if c in board.columns
    ]
    print(board[cols].to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="amlgraph", description="AML detection on the Elliptic graph")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download Elliptic CSVs from the PyG mirror")
    d.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    d.add_argument("--force", action="store_true")
    d.set_defaults(func=_cmd_download)

    s = sub.add_parser("describe", help="print per-step class counts")
    s.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    s.add_argument("--plot", type=Path, default=None, help="optional PNG path")
    s.set_defaults(func=_cmd_describe)

    y = sub.add_parser("synth", help="write a synthetic dataset in raw Elliptic format")
    y.add_argument("--out", type=Path, default=Path("data/raw/synthetic"))
    y.add_argument("--seed", type=int, default=0)
    y.add_argument("--steps", type=int, default=6)
    y.add_argument("--nodes", type=int, default=40)
    y.set_defaults(func=_cmd_synth)

    r = sub.add_parser("run", help="run one experiment config")
    r.add_argument("config", type=Path)
    r.set_defaults(func=_cmd_run)

    lb = sub.add_parser("leaderboard", help="print the leaderboard")
    lb.add_argument("--runs-dir", type=Path, default=Path("runs"))
    lb.set_defaults(func=_cmd_leaderboard)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
