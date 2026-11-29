"""Reading a release folder, the tar reference, the scoring code and the submission writer."""
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plathfp import io, metrics, submission

ROOT = Path(__file__).resolve().parent.parent


def tiny_split(root: Path, split: str = "train", n: int = 25) -> np.ndarray:
    rng = np.random.default_rng(0)
    X = rng.integers(-32767, 32767, (n, 64, 2), dtype=np.int16)
    (root / split).mkdir(parents=True)
    np.save(root / split / "X.npy", X)
    meta = pd.DataFrame({"example_id": [f"e{i}" for i in range(n)], "idx": np.arange(n),
                         "transmission_id": ["tx_a"] * 15 + ["tx_b"] * 10,
                         "window_index": list(range(15)) + list(range(10)),
                         "receiver": "pluto", "frequency_hz": 446068750, "label": ["D01"] * 15 + ["D02"] * 10,
                         "run": 1.0})
    meta.to_csv(root / split / "meta.csv", index=False)
    return X


def test_to_complex_scaling():
    z = io.to_complex(np.array([[32767, 0], [0, -32767], [16384, 16384]], np.int16))
    assert z.dtype == np.complex64
    assert np.allclose(z, [1, -1j, (1 + 1j) * 16384 / 32767])


def test_load_split_and_alignment_check(tmp_path):
    X = tiny_split(tmp_path)
    Xr, meta = io.load_split(tmp_path, "train")
    assert np.array_equal(Xr, X) and str(meta.run.dtype) == "Int64"
    bad = pd.read_csv(tmp_path / "train" / "meta.csv")
    bad.loc[0, "idx"] = 5
    bad.to_csv(tmp_path / "train" / "meta.csv", index=False)
    with pytest.raises(ValueError, match="not aligned"):
        io.load_split(tmp_path, "train")


def test_array_inside_a_tar_reads_like_the_file(tmp_path):
    X = tiny_split(tmp_path / "release")
    tar = tmp_path / "release.tar"
    with tarfile.open(tar, "w") as t:
        t.add(tmp_path / "release", arcname="release")
    npy = tmp_path / "release" / "train" / "X.npy"
    npy.unlink()                                             # only the tar holds the array now
    io.write_tarref(tar, "release/train/X.npy", str(npy) + ".tarref")
    Xr, meta = io.load_split(tmp_path / "release", "train")
    assert np.array_equal(np.asarray(Xr), X) and len(meta) == len(X)


def test_segment_key_and_dry_run_subset(tmp_path):
    tiny_split(tmp_path)
    _, meta = io.load_meta(tmp_path, "train")
    key = io.segment_key(meta, "train")
    assert key.nunique() == 3 and key.iloc[0] == "tx_a_0" and key.iloc[14] == "tx_a_1"
    assert (io.segment_key(meta, "test") == meta.transmission_id).all()
    _, small = io.load_meta(tmp_path, "train", limit=1)
    assert len(small) == 20 and list(small.index) == list(range(20))        # first segment per device


def test_metrics_copy_is_the_organisers_file():
    ours = (ROOT / "plathfp" / "metrics.py").read_text()
    theirs = (ROOT / "starter" / "evaluate.py").read_text()
    assert ours.endswith(theirs)
    assert all(line.startswith("#") for line in ours[: -len(theirs)].splitlines())


def test_open_set_metrics_on_a_toy_case():
    y = np.array(["D01", "D01", "D02", "unknown", "unknown", "unknown"])
    p = np.array(["D01", "D02", "D02", "unknown", "unknown", "D01"])
    f1 = metrics._macro_f1(y, p)
    assert np.isclose(f1, np.mean([0.5, 2 / 3, 0.8]))
    assert metrics._auroc(np.array([0.9, 0.8]), np.array([0.1, 0.85])) == 0.75
    df = pd.DataFrame({"label": y, "pred": p, "unknown_score": [0.1, 0.2, 0.3, 0.9, 0.8, 0.4]})
    m = metrics.metrics(df)
    assert m["known_acc"] == pytest.approx(2 / 3) and m["unknown_tpr"] == pytest.approx(2 / 3)
    assert m["unknown_auroc"] == 1.0 and m["known_fpr"] == 0.0


def test_submission_writer_validates_what_it_wrote(tmp_path):
    meta = pd.DataFrame({"example_id": [f"e{i}" for i in range(20)], "transmission_id": ["s1"] * 10 + ["s2"] * 10})
    T = pd.DataFrame({"pred": ["D03", "unknown"], "unknown_score": [0.1234567, 0.9], "cluster": ["", "U1"]},
                     index=["s1", "s2"])
    sub = submission.write(T, meta, tmp_path / "sub.csv")
    back = pd.read_csv(tmp_path / "sub.csv")
    assert list(back.columns) == ["example_id", "pred", "unknown_score", "cluster"] and len(back) == 20
    assert back.unknown_score.iloc[0] == 0.123457 and back.cluster.iloc[-1] == "U1"
    assert len(sub) == 20
    with pytest.raises(ValueError):
        submission.write(T.assign(unknown_score=np.nan), meta, tmp_path / "bad.csv")
