"""Writing the submission CSV."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import metrics


def write(T: pd.DataFrame, test_meta: pd.DataFrame, path: Path) -> pd.DataFrame:
    """One row per test window, in meta order: example_id, pred, unknown_score (6 decimals), cluster.

    The file is read back and checked with the organisers' ``validate``; every window of
    a segment must carry the same prediction.
    """
    sub = test_meta[["example_id", "transmission_id"]].join(T[["pred", "unknown_score", "cluster"]], on="transmission_id")
    sub = sub.drop(columns="transmission_id")
    sub["unknown_score"] = sub.unknown_score.round(6)
    sub.to_csv(path, index=False)
    chk = pd.read_csv(path)
    metrics.validate(chk, test_meta[["example_id"]].assign(label="unknown"))
    chk = chk.merge(test_meta[["example_id", "transmission_id"]], on="example_id")
    assert (chk.groupby("transmission_id").pred.nunique() == 1).all()
    return sub
