"""CORE (Rafael writes): temporal train / validation / test splits.

Why temporal: a deployed AML model scores transactions that happen after it was trained.
A random split lets the model see the same time step (often the same connected component,
the same illicit actor) in train and test, which inflates every metric. Elliptic has no edges
between time steps, so splitting by time step also means no edges cross the split boundary.

Conventions:
- step ranges are inclusive tuples ``(first, last)``, e.g. ``(1, 30)``;
- masks are boolean NumPy arrays of length N (one entry per node);
- with ``labelled_only=True`` a mask is True only for nodes with label 0 or 1 (never -1).
  Unknown nodes still take part in GNN message passing; they just never enter a loss or a metric.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

StepRange = tuple[int, int]


@dataclass(frozen=True)
class TemporalSplit:
    train: np.ndarray  # (N,) bool
    val: np.ndarray  # (N,) bool
    test: np.ndarray  # (N,) bool
    train_steps: StepRange
    val_steps: StepRange
    test_steps: StepRange

    def sizes(self) -> dict[str, int]:
        return {
            "train": int(self.train.sum()),
            "val": int(self.val.sum()),
            "test": int(self.test.sum()),
        }


def step_mask(time_step: np.ndarray, steps: StepRange) -> np.ndarray:
    """Boolean mask of nodes whose time step lies in the inclusive range ``steps``.

    Hints: one line with ``&``. Check the inclusive upper bound with a test.
    """
    raise NotImplementedError("Rafael: return (time_step >= first) & (time_step <= last)")


def temporal_split(
    time_step: np.ndarray,
    y: np.ndarray,
    train_steps: StepRange = (1, 30),
    val_steps: StepRange = (31, 34),
    test_steps: StepRange = (35, 49),
    labelled_only: bool = True,
) -> TemporalSplit:
    """Build train/val/test masks from time-step ranges.

    Must raise ``ValueError`` if:
    - ranges overlap or are out of order (train must end before val starts, val before test);
    - any of the three masks ends up empty;
    - the training split contains no illicit node (you cannot learn the positive class).

    Hints:
    - build each mask with ``step_mask`` then AND with ``y >= 0`` when ``labelled_only``;
    - the default ranges match Weber et al. (train 1-34 in the paper, here 1-30 + val 31-34,
      test 35-49). Ask yourself why the validation block sits right before the test block.
    """
    raise NotImplementedError(
        "Rafael: validate ranges, build three masks with step_mask, AND with labelled mask, "
        "check none empty and train has positives, return TemporalSplit"
    )


def expanding_window_splits(
    time_step: np.ndarray,
    y: np.ndarray,
    first_train_end: int = 20,
    val_len: int = 4,
    test_len: int = 5,
    stride: int = 5,
    last_step: int = 49,
) -> list[TemporalSplit]:
    """Walk-forward folds: train on [1, k], validate on the next ``val_len`` steps, test on the
    following ``test_len`` steps; then move k forward by ``stride``. Stop when the test window
    would pass ``last_step``.

    Used in milestone 4 to show how performance changes as the test window moves past step 43.

    Example with defaults: train 1-20 / val 21-24 / test 25-29, then train 1-25 / val 26-29 /
    test 30-34, ... The last fold must have test end <= 49.
    """
    raise NotImplementedError(
        "Rafael: loop k from first_train_end in steps of stride, call temporal_split for each fold"
    )
