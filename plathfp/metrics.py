# Scoring code of the challenge, copied without changes from the organisers' starter kit
# (starter/evaluate.py). MIT licence, Copyright (c) 2026 Plath GmbH & Co. KG, see
# starter/LICENSE. The pipeline uses validate(), _macro_f1() and _auroc() from it.
# tests/test_io_metrics.py checks that this copy and starter/evaluate.py stay identical.
"""Official scoring code of the PLATH RF fingerprinting challenge.

The leaderboard server runs exactly this code. Use it locally on the validation split:

    python evaluate.py submission_val.csv ../release/val/solution.csv

Submission CSV, one row per window of the split
    example_id      id from the split's meta.csv
    pred            predicted device id (e.g. "D03") or "unknown"
    unknown_score   number, higher = more likely an unseen device
                    (used for the threshold-free open-set metric AUROC)
    cluster         OPTIONAL. Any name or number: windows you believe come from the same
                    unseen radio share a value (mission task "Discover")

Solution CSV (hidden for the test split)
    example_id, label ("D01" ... or "unknown"), condition, [usage], [device]

Metrics
    open_f1         PRIMARY. Macro-F1 over all known devices plus the class "unknown".
                    Rewards correct identification AND correct rejection.
    known_acc       accuracy on windows of known devices ("unknown" counts as wrong)
    unknown_auroc   AUROC of unknown_score, unknown vs. known windows
    unknown_tpr     share of unknown windows flagged as "unknown"
    known_fpr       share of known windows wrongly flagged as "unknown"
    unknown_tpr_at_5fpr
                    alert budget: share of unknown windows found when the threshold on
                    unknown_score is set so that 5 % of the known windows raise an alert
    discover_ari    adjusted Rand index between your `cluster` column and the true radio,
                    over the windows of unseen devices (1 = every unseen radio in its own
                    group, 0 = no better than chance). nan without a `cluster` column or
                    when the solution does not name the radios (validation split).
Every metric is reported overall and per `condition`.

The validation split has no unknown devices, so unknown_* metrics are undefined (nan)
there. Use `baseline.py --holdout all` or `load.holdout_device` to estimate them.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

UNKNOWN = "unknown"
REQUIRED = ("example_id", "pred", "unknown_score")
OPTIONAL = ("cluster",)


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUROC (ties count 0.5); nan if a class is missing."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _tpr_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float) -> float:
    """Share of ``pos`` above the threshold that lets a share ``fpr`` of ``neg`` through."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean(pos > np.quantile(neg, 1 - fpr)))


def _ari(truth: np.ndarray, groups: np.ndarray) -> float:
    """Adjusted Rand index of two groupings of the same items (1 = identical, 0 = chance)."""
    pairs = lambda n: n * (n - 1) / 2
    t = pd.crosstab(truth, groups).to_numpy(dtype=float)
    both, a, b = pairs(t).sum(), pairs(t.sum(1)).sum(), pairs(t.sum(0)).sum()
    expected, best = a * b / max(pairs(t.sum()), 1), (a + b) / 2
    return 1.0 if best == expected else float((both - expected) / (best - expected))


def _discover(df: pd.DataFrame) -> float:
    """Grouping quality on the windows of unseen devices; nan if it cannot be scored.

    Windows without a ``cluster`` value are grouped by their ``pred``: an unseen radio that
    was matched to a known device counts as merged with it.
    """
    if "cluster" not in df.columns or "device" not in df.columns or len(df) == 0:
        return float("nan")
    groups = np.where(df.cluster != "", "cluster:" + df.cluster, "pred:" + df.pred)
    return _ari(df.device.to_numpy(), groups)


def _macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    """Macro-F1 over the classes present in the ground truth ``y``."""
    f1s = []
    for c in np.unique(y):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else float("nan")


def metrics(df: pd.DataFrame) -> dict[str, float]:
    """All metrics for a merged frame with columns label, pred, unknown_score."""
    y, p = df.label.to_numpy(), df.pred.to_numpy()
    s = df.unknown_score.to_numpy(float)
    kn, un = y != UNKNOWN, y == UNKNOWN
    return {
        "n": int(len(df)),
        "open_f1": _macro_f1(y, p),
        "known_acc": float(np.mean(p[kn] == y[kn])) if kn.any() else float("nan"),
        "unknown_auroc": _auroc(s[un], s[kn]),
        "unknown_tpr": float(np.mean(p[un] == UNKNOWN)) if un.any() else float("nan"),
        "known_fpr": float(np.mean(p[kn] == UNKNOWN)) if kn.any() else float("nan"),
        "unknown_tpr_at_5fpr": _tpr_at_fpr(s[un], s[kn], 0.05),
        "discover_ari": _discover(df[un]),
    }


def validate(sub: pd.DataFrame, sol: pd.DataFrame) -> pd.DataFrame:
    """Check a submission against the solution and return both merged.

    Raises:
        ValueError with a readable message if a column is missing, an id is duplicated,
        missing or not part of the split, a score is not a finite number, or a
        prediction is neither a device id ("D" + digits) nor "unknown".
    """
    if missing := set(REQUIRED) - set(sub.columns):
        raise ValueError(f"submission is missing columns: {sorted(missing)}")
    if sub.example_id.duplicated().any():
        raise ValueError("duplicate example_id in submission")
    sub = sub.assign(pred=sub.pred.astype(str).str.strip())
    cols = list(REQUIRED) + [c for c in OPTIONAL if c in sub.columns]
    if "cluster" in sub.columns:        # empty = no group given for this window
        sub = sub.assign(cluster=sub.cluster.fillna("").astype(str).str.strip().replace("nan", ""))
    if not np.isfinite(pd.to_numeric(sub.unknown_score, errors="coerce")).all():
        raise ValueError("unknown_score must be a finite number for every row")
    m = sol.merge(sub[cols], on="example_id", how="left")
    if m.pred.isna().any():
        raise ValueError(f"{int(m.pred.isna().sum())} example_ids from the split are missing in the submission")
    extra = set(sub.example_id) - set(sol.example_id)
    if extra:
        raise ValueError(f"{len(extra)} unknown example_ids in submission, e.g. {sorted(extra)[:3]}")
    # any "D<digits>" is accepted, so the check does not reveal which devices are in the test set
    bad = set(m.pred) - set(sol.label) - {UNKNOWN} - set(sub.pred[sub.pred.str.match(r"^D\d+$")])
    if bad:
        raise ValueError(f"invalid pred values: {sorted(bad)[:5]}")
    return m


def score(sub: pd.DataFrame, sol: pd.DataFrame, usage: str | None = None) -> dict[str, dict[str, float]]:
    """Validate and score a submission.

    Args:
        sub: submission frame (see module docstring).
        sol: solution frame.
        usage: None scores all rows; "public" / "private" only rows with that usage.

    Returns:
        {"overall": metrics, "<condition>": metrics, ...}
    """
    m = validate(sub, sol)
    if usage is not None and "usage" in m.columns:
        m = m[m.usage == usage]
    out = {"overall": metrics(m)}
    if "condition" in m.columns:
        for c, g in m.groupby("condition"):
            out[str(c)] = metrics(g)
    return out


def format_table(res: dict[str, dict[str, float]]) -> str:
    """Pretty-print the result of ``score`` as a table."""
    t = pd.DataFrame(res).T
    return t.assign(n=t.n.astype(int)).to_string(float_format=lambda v: f"{v:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score a submission CSV against a solution CSV.",
                                 epilog="Example: python evaluate.py submission_val.csv ../release/val/solution.csv")
    ap.add_argument("submission", help="your CSV with example_id, pred, unknown_score")
    ap.add_argument("solution", help="solution CSV, e.g. ../release/val/solution.csv")
    a = ap.parse_args()
    print(format_table(score(pd.read_csv(a.submission), pd.read_csv(a.solution))))


if __name__ == "__main__":
    main()
