"""Tests for the official scoring code.

    python test_evaluate.py        (or: pytest test_evaluate.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluate as ev


def _solution() -> pd.DataFrame:
    labels = ["D01"] * 40 + ["D02"] * 40 + ["unknown"] * 20
    return pd.DataFrame({"example_id": [f"e{i}" for i in range(100)], "label": labels,
                         "condition": ["a", "b"] * 50, "usage": ["public", "private"] * 50})


def _perfect(sol: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"example_id": sol.example_id, "pred": sol.label,
                         "unknown_score": (sol.label == "unknown").astype(float)})


def _raises(sub: pd.DataFrame, sol: pd.DataFrame, text: str) -> None:
    try:
        ev.score(sub, sol)
    except ValueError as e:
        assert text in str(e), f"expected '{text}' in '{e}'"
    else:
        raise AssertionError(f"no error raised, expected '{text}'")


def test_perfect_submission_scores_one():
    sol = _solution()
    o = ev.score(_perfect(sol), sol)["overall"]
    assert o["open_f1"] == o["known_acc"] == o["unknown_auroc"] == o["unknown_tpr"] == 1.0
    assert o["known_fpr"] == 0.0
    assert o["unknown_tpr_at_5fpr"] == 1.0


def test_everything_unknown():
    sol = _solution()
    sub = _perfect(sol).assign(pred="unknown")
    o = ev.score(sub, sol)["overall"]
    assert o["known_acc"] == 0.0 and o["unknown_tpr"] == 1.0 and o["known_fpr"] == 1.0
    assert abs(o["open_f1"] - (2 * 20 / (2 * 20 + 80)) / 3) < 1e-12   # F1 of "unknown" only, over 3 classes


def test_random_scores_are_near_chance():
    sol = _solution()
    rng = np.random.default_rng(0)
    sub = _perfect(sol).assign(unknown_score=rng.random(len(sol)))
    assert 0.3 < ev.score(sub, sol)["overall"]["unknown_auroc"] < 0.7


def test_conditions_and_usage():
    sol = _solution()
    res = ev.score(_perfect(sol), sol, usage="public")
    assert set(res) == {"overall", "a"}            # public rows are exactly condition "a" here
    assert res["overall"]["n"] == 50


def test_row_order_does_not_matter():
    sol = _solution()
    sub = _perfect(sol).sample(frac=1, random_state=1)
    assert ev.score(sub, sol)["overall"]["open_f1"] == 1.0


def test_validation_errors():
    sol = _solution()
    sub = _perfect(sol)
    _raises(sub.drop(columns="unknown_score"), sol, "missing columns")
    _raises(pd.concat([sub, sub.iloc[:1]]), sol, "duplicate example_id")
    _raises(sub.iloc[1:], sol, "missing in the submission")
    _raises(pd.concat([sub, pd.DataFrame({"example_id": ["x"], "pred": ["D01"], "unknown_score": [0]})]),
            sol, "unknown example_ids")
    _raises(sub.assign(unknown_score=np.nan), sol, "finite number")
    _raises(sub.assign(pred="cat"), sol, "invalid pred")


def test_unseen_device_ids_are_accepted():
    # any D<digits> is allowed so the check does not reveal which devices are in the test set
    sol = _solution()
    ev.score(_perfect(sol).assign(pred="D99"), sol)


def test_alert_budget():
    sol = _solution()
    rng = np.random.default_rng(0)
    unknown = (sol.label == "unknown").to_numpy()
    # known scores uniform in [0, 1); half of the unknown windows clearly above, half below
    score = np.where(unknown, np.where(np.arange(len(sol)) % 4 < 2, 2.0, -1.0), rng.random(len(sol)))
    o = ev.score(_perfect(sol).assign(unknown_score=score), sol)["overall"]
    assert o["unknown_tpr_at_5fpr"] == 0.5
    assert ev.score(_perfect(sol).assign(unknown_score=0.0), sol)["overall"]["unknown_tpr_at_5fpr"] == 0.0


def test_discover():
    sol = _solution()
    unknown = (sol.label == "unknown").to_numpy()
    sol["device"] = np.where(unknown, np.where(np.arange(len(sol)) % 2 == 0, "X1", "X2"), sol.label)
    sub = _perfect(sol)
    assert np.isnan(ev.score(sub, sol)["overall"]["discover_ari"])                      # no cluster column
    assert np.isnan(ev.score(sub.assign(cluster=1), sol.drop(columns="device"))["overall"]["discover_ari"])
    right = sub.assign(cluster=np.where(sol.device == "X1", "a", "b"))
    assert ev.score(right, sol)["overall"]["discover_ari"] == 1.0
    assert ev.score(right.assign(cluster=np.where(sol.device == "X1", 7, 3)), sol)["overall"]["discover_ari"] == 1.0
    assert ev.score(sub.assign(cluster="one group"), sol)["overall"]["discover_ari"] == 0.0
    # windows without a cluster fall back to pred: here every unseen window is "unknown" -> one group
    assert ev.score(sub.assign(cluster=np.nan), sol)["overall"]["discover_ari"] == 0.0
    # an unseen radio matched to a known device is merged with it, the rest keeps its group
    merged = right.assign(pred=np.where(sol.device == "X1", "D01", right.pred), cluster=np.where(sol.device == "X1", "", "b"))
    assert ev.score(merged, sol)["overall"]["discover_ari"] == 1.0
    assert ev.score(right, sol)["overall"]["open_f1"] == 1.0                             # other metrics untouched


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
