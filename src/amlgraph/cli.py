"""PLUMBING: command-line interface.

uv run amlgraph download                      # fetch the 3 Elliptic CSVs (~150 MB unzipped)
uv run amlgraph describe                      # per-time-step class counts + plot
uv run amlgraph synth --out data/raw/synthetic  # write a tiny fake dataset in raw format
uv run amlgraph run configs/rf.yaml           # train + evaluate + explain one config
uv run amlgraph run configs/gcn.yaml --seeds 42 43 44 --set data.feature_set=local
uv run amlgraph walkforward configs/rf.yaml   # retrain on an expanding window of time steps
uv run amlgraph leaderboard                   # print runs/leaderboard.csv
uv run amlgraph summarise                     # reports/: results tables and README figures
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
    src_step, dst_step = g.time_step[g.edge_index]
    print(f"edges between different time steps={int((src_step != dst_step).sum())}")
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
    from amlgraph.pipeline import load_data, run_experiment

    cfg = load_config(args.config, args.set)
    graph = load_data(cfg)
    for seed in args.seeds or [cfg.seed]:
        out = run_experiment(cfg.model_copy(update={"seed": seed}), graph=graph)
        print(f"run dir: {out.run_dir}")
        split, res = ("val", out.val) if out.test is None else ("test", out.test)
        for k, v in res.summary.items():
            print(f"{split}_{k}: {v:.4f}" if isinstance(v, float) else f"{split}_{k}: {v}")
    return 0


def _cmd_walkforward(args: argparse.Namespace) -> int:
    from amlgraph.config import load_config
    from amlgraph.pipeline import load_data
    from amlgraph.walkforward import walk_forward

    cfg = load_config(args.config, args.set)
    graph = load_data(cfg)
    for seed in args.seeds or [cfg.seed]:
        for out in walk_forward(
            cfg.model_copy(update={"seed": seed}), graph=graph, only=args.folds
        ):
            assert out.test is not None
            s = out.test.summary
            print(f"{out.run_dir.name}: pr_auc={s['pr_auc']:.4f} f1={s['f1']:.4f}")
    return 0


def _cmd_summarise(args: argparse.Namespace) -> int:
    from amlgraph.summary import write_summary

    for path in write_summary(args.runs_dir, args.out, args.figures):
        print(path)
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
            "seed",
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
    r.set_defaults(func=_cmd_run)

    w = sub.add_parser("walkforward", help="run one config on every expanding-window fold")
    w.add_argument("--folds", type=int, nargs="+", help="only these folds, counted from 1")
    w.set_defaults(func=_cmd_walkforward)
    for q in (r, w):
        q.add_argument("config", type=Path)
        q.add_argument("--seeds", type=int, nargs="+", help="one run per seed (default: config)")
        q.add_argument(
            "--set", nargs="+", default=[], metavar="KEY=VALUE", help="override config fields"
        )

    sm = sub.add_parser("summarise", help="write results tables and figures from saved runs")
    sm.add_argument("--runs-dir", type=Path, default=Path("runs"))
    sm.add_argument("--out", type=Path, default=Path("reports"))
    sm.add_argument("--figures", nargs="+", help="experiment names to plot (default: top 3 on val)")
    sm.set_defaults(func=_cmd_summarise)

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
