"""Data loading helpers for the PLATH RF fingerprinting challenge.

    from load import load_split, to_complex
    X, meta = load_split("../release", "train")   # X: (N, L, 2) int16, memory-mapped
    z = to_complex(X[:16])                         # (16, L) complex64

Each row of X is one 0.5 s window of complex baseband (I/Q) centred on the
transmitter's channel, sampled at ``meta.fs`` (about 200 kS/s). ``meta.csv`` has one
row per window, aligned with X by the column ``idx``.

The validation split contains known devices only. To estimate open-set performance
locally, hold one known device out with ``holdout_device`` (leave-one-device-out). To
estimate how a model copes with changed conditions, train on one receiver and validate on
the other with ``holdout_receiver``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

UNKNOWN = "unknown"


def load_split(root: str | Path, split: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Load one split ("train", "val" or "test").

    Returns:
        X: int16 array (N, L, 2), memory-mapped (cheap to open, read on access).
        meta: one row per window; ``meta.idx[i] == i``.
    """
    root = Path(root) / split
    X = np.load(root / "X.npy", mmap_mode="r")
    meta = pd.read_csv(root / "meta.csv")
    if "run" in meta:
        meta["run"] = meta["run"].astype("Int64")      # run number as integer (1, not 1.0)
    if len(meta) != len(X) or not (meta.idx.to_numpy() == np.arange(len(X))).all():
        raise ValueError(f"{root}: meta.csv is not aligned with X.npy")
    return X, meta


def to_complex(X: np.ndarray) -> np.ndarray:
    """int16 I/Q (..., 2) -> complex64 (...).

    I and Q are each scaled to [-1, 1] (every transmission is normalised to its peak
    component), so the magnitude |z| is at most sqrt(2).
    """
    X = np.asarray(X, dtype=np.float32)
    return ((X[..., 0] + 1j * X[..., 1]) / 32767.0).astype(np.complex64)


def holdout_device(train_meta: pd.DataFrame, val_meta: pd.DataFrame,
                   device: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Simulate an unseen device locally (leave-one-device-out).

    Args:
        train_meta, val_meta: metadata of the train and val splits.
        device: known device id to hold out, e.g. "D03".

    Returns:
        train_mask: boolean mask over train rows; False for the held-out device.
            Train only on ``X_train[train_mask]``.
        val_solution: ``example_id, label, condition`` for the val split with the
            held-out device relabelled as "unknown", ready for ``evaluate.score``.
    """
    if device not in set(train_meta.label):
        raise ValueError(f"{device} is not a known device; choose from {sorted(set(train_meta.label))}")
    train_mask = (train_meta.label != device).to_numpy()
    sol = val_meta[["example_id", "label"]].copy()
    sol.loc[sol.label == device, "label"] = UNKNOWN
    sol["condition"] = f"holdout_{device}"
    return train_mask, sol


def holdout_receiver(train_meta: pd.DataFrame, val_meta: pd.DataFrame,
                     receiver: str) -> tuple[np.ndarray, np.ndarray]:
    """Simulate changed conditions locally: keep one receiver out of training.

    Args:
        train_meta, val_meta: metadata of the train and val splits.
        receiver: "hackrf" or "pluto", the receiver the model must not see in training.

    Returns:
        train_mask: boolean mask over train rows; False for the held-out receiver.
        val_mask: boolean mask over val rows; True for the held-out receiver. Report
            accuracy on ``val[val_mask]`` (unseen receiver) next to ``val[~val_mask]``.
    """
    if receiver not in set(train_meta.receiver):
        raise ValueError(f"{receiver} is not a receiver; choose from {sorted(set(train_meta.receiver))}")
    return (train_meta.receiver != receiver).to_numpy(), (val_meta.receiver == receiver).to_numpy()


def read_sigmf(stem: str | Path) -> tuple[np.ndarray, dict]:
    """Read one full-length burst from ``release/bursts/<stem>.sigmf-{meta,data}``.

    Returns:
        z: complex64 samples of the whole transmission.
        meta: the SigMF metadata (device id in ``meta["global"]["edth:device"]``).
    """
    stem = str(stem).removesuffix(".sigmf-meta").removesuffix(".sigmf-data")
    with open(stem + ".sigmf-meta") as f:
        meta = json.load(f)
    a = np.fromfile(stem + ".sigmf-data", dtype="<i2").reshape(-1, 2)
    return to_complex(a), meta
