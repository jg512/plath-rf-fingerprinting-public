"""The whole pipeline on a synthetic release. Slow: run with ``python -m pytest -m slow``."""
import pandas as pd
import pytest

from plathfp import metrics, run
from plathfp.synth import make_release


@pytest.mark.slow
def test_pipeline_on_a_synthetic_release(tmp_path):
    data = make_release(tmp_path / "release", seed=3, train_runs=3, segments=1, test_segments=3)
    out = tmp_path / "submission.csv"
    run.main(["--data", str(data), "--out", str(out), "--work", str(tmp_path / "work"), "--workers", "2"])

    sub = pd.read_csv(out, keep_default_na=False)
    meta = pd.read_csv(data / "test" / "meta.csv")
    assert list(sub.example_id) == list(meta.example_id)
    metrics.validate(sub, meta[["example_id"]].assign(label="unknown"))
    assert (sub.groupby(meta.transmission_id).pred.nunique() == 1).all()         # one call per 5 s segment
    assert sub.unknown_score[sub.pred == "unknown"].min() > sub.unknown_score[sub.pred != "unknown"].max()
    assert (sub.cluster[sub.pred != "unknown"] == "").all()

    # what the simulated session contains: every known radio is found at both sites it
    # transmits on, and radios outside the library are not all swallowed by known labels
    T = pd.read_pickle(tmp_path / "work" / "scored_test.pkl")
    assert (T.anchor == "D02 line").all()
    assert {"D01", "D02", "D03", "D04", "D05", "unknown"} == set(T.pred)
    assert (T.pred[T.mk_final == "spur"] == "D02").all()
    far = T[(T.mk_final == "plain") & (T.rel_ppm > 2)]                           # the radio at +2.3 ppm
    assert len(far) == 6 and (far.pred == "unknown").all()

    # a second run of the last stage alone gives the same file
    before = out.read_bytes()
    run.main(["--data", str(data), "--out", str(out), "--work", str(tmp_path / "work"), "--stages", "cluster"])
    assert out.read_bytes() == before
