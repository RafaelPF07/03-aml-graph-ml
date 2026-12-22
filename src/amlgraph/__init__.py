"""amlgraph: anti-money-laundering detection on the Elliptic Bitcoin transaction graph.

Module map (see CLAUDE.md for the core/plumbing rule):

CORE (Rafael writes):     splits, losses, thresholds, metrics, models.gcn_scratch, explain.report
PLUMBING (Claude writes): data, synthetic, config, models.tabular, models.gnn, train, tracking,
                          plotting, pipeline, explain.attributions, explain.neighbourhood, cli
"""

__version__ = "0.1.0"

ILLICIT = 1
LICIT = 0
UNKNOWN = -1
SHUTDOWN_STEP = 43  # dark market closure reported by Weber et al. (2019)
