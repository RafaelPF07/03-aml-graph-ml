"""CORE (implemented by Claude at Rafael's request, see docs/DECISIONS.md D7): temporal train / validation / test splits.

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

    Both ends count: ``(31, 34)`` covers four steps.
    """
    first, last = steps
    return (time_step >= first) & (time_step <= last)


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

    The default test range matches Weber et al. (they train on 1-34; here 1-30 plus validation
    31-34). Validation sits directly before test so that the frozen threshold is chosen on the
    data most like what comes next.
    """
    ranges = {"train": train_steps, "val": val_steps, "test": test_steps}
    for name, (first, last) in ranges.items():
        if first > last:
            raise ValueError(f"{name} range {(first, last)} is reversed")
    if not (train_steps[1] < val_steps[0] and val_steps[1] < test_steps[0]):
        raise ValueError(f"ranges must be ordered train < val < test without overlap: {ranges}")

    masks = {name: step_mask(time_step, steps) for name, steps in ranges.items()}
    if labelled_only:
        labelled = y >= 0
        masks = {name: m & labelled for name, m in masks.items()}
    for name, m in masks.items():
        if not m.any():
            raise ValueError(f"{name} split {ranges[name]} contains no nodes")
    if not (y[masks["train"]] == 1).any():
        raise ValueError(f"training split {train_steps} contains no illicit node")

    return TemporalSplit(
        train=masks["train"],
        val=masks["val"],
        test=masks["test"],
        train_steps=train_steps,
        val_steps=val_steps,
        test_steps=test_steps,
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

    Used in milestone 5 to show how performance changes as the test window moves past step 43.

    Example with defaults: train 1-20 / val 21-24 / test 25-29, then train 1-25 / val 26-29 /
    test 30-34, ... The last fold must have test end <= 49. With ``stride == test_len`` the test
    windows tile the timeline: each step is tested once.
    """
    if min(first_train_end, val_len, test_len, stride) < 1:
        raise ValueError("first_train_end, val_len, test_len and stride must all be >= 1")
    folds = []
    k = first_train_end
    while k + val_len + test_len <= last_step:
        val_end = k + val_len
        folds.append(
            temporal_split(
                time_step,
                y,
                train_steps=(1, k),
                val_steps=(k + 1, val_end),
                test_steps=(val_end + 1, val_end + test_len),
            )
        )
        k += stride
    return folds
