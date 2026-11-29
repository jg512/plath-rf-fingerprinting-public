"""Embedding baseline: the open-set pattern in its simplest form.

Instead of a classifier that must pick one of the known devices, map every window to an
embedding and compare it with a library of known devices:

  * embedding = linear discriminant analysis (LDA) of the log power spectrum, a linear
                projection that pulls windows of the same device together
  * library   = one centroid per known device (mean embedding of its training windows)
  * decision  = nearest centroid; "unknown" if the distance exceeds a threshold chosen
                so that 5 % of the known validation windows are rejected
  * unknown_score = distance to the nearest centroid
  * optional: average the embeddings of all windows of a transmission (--aggregate)

Replace the LDA by any neural encoder (e.g. a 1D CNN on I/Q trained with a metric-learning
loss) and keep the rest: that is the structure the challenge asks for. The features are
still naive, so expect it to fail in the same places as baseline.py.

Usage
    python embedding_baseline.py --data ../release --out .
    python embedding_baseline.py --data ../release --holdout all --aggregate
    python embedding_baseline.py --data ../release --plot embedding.png
    python embedding_baseline.py --data ../release --events events.jsonl
        also writes one JSON line per 5 s test segment (decision, distances to the library,
        embedding): a ready-made sensor feed if you want to build the system around the
        model instead of the model itself
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import evaluate as ev
from features import log_psd
from load import holdout_device, load_split


class CentroidLibrary:
    """Embedding model + one centroid per known device."""

    def __init__(self) -> None:
        self.encoder: Pipeline = make_pipeline(
            StandardScaler(), LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto"))

    def fit(self, F: np.ndarray, y: np.ndarray) -> "CentroidLibrary":
        E = self.encoder.fit(F, y).transform(F)
        self.classes = np.unique(y)
        self.centroids = np.stack([E[y == c].mean(0) for c in self.classes])
        return self

    def embed(self, F: np.ndarray) -> np.ndarray:
        """Embedding of each row, shape (N, n_devices - 1)."""
        return self.encoder.transform(F)

    def nearest(self, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest known device and the distance to its centroid for each embedding."""
        d = np.linalg.norm(E[:, None, :] - self.centroids[None], axis=-1)
        return self.classes[d.argmin(1)], d.min(1)


def aggregate(E: np.ndarray, meta: pd.DataFrame) -> np.ndarray:
    """Replace each embedding by the mean embedding of its transmission (transmission_id)."""
    g = meta.transmission_id.to_numpy()
    means = pd.DataFrame(E).groupby(g).transform("mean")
    return means.to_numpy()


def predict(lib: CentroidLibrary, E: np.ndarray, meta: pd.DataFrame, tau: float) -> pd.DataFrame:
    dev, dist = lib.nearest(E)
    return pd.DataFrame({"example_id": meta.example_id,
                         "pred": np.where(dist <= tau, dev, ev.UNKNOWN), "unknown_score": dist})


def write_events(lib: CentroidLibrary, E: np.ndarray, meta: pd.DataFrame, tau: float, path: Path) -> None:
    """One JSON line per transmission segment: what a sensor running this model would report.

    Fields: segment id, receiver, frequency, decision (device id or "unknown"), share of
    the segment's windows that agree with it, distance to every library entry, the
    rejection threshold and the segment's mean embedding.
    """
    dev, dist = lib.nearest(E)
    pred = np.where(dist <= tau, dev, ev.UNKNOWN)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for seg, idx in meta.groupby("transmission_id", sort=False).indices.items():
            votes = pd.Series(pred[idx]).value_counts()
            centre = E[idx].mean(0)
            d = np.linalg.norm(lib.centroids - centre, axis=1)
            f.write(json.dumps({
                "segment": seg, "receiver": meta.receiver.iloc[idx[0]], "frequency_hz": int(meta.frequency_hz.iloc[idx[0]]),
                "windows": int(len(idx)), "decision": votes.index[0], "agreement": round(float(votes.iloc[0] / len(idx)), 2),
                "distance": {c: round(float(x), 3) for c, x in zip(lib.classes, d)}, "threshold": round(tau, 3),
                "embedding": [round(float(x), 4) for x in centre]}) + "\n")
    print(f"wrote {path} ({meta.transmission_id.nunique()} segments)")


def plot(E: np.ndarray, meta: pd.DataFrame, path: Path) -> None:
    """Scatter of the first two embedding dimensions, coloured by device, marker by receiver."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, dev in enumerate(sorted(meta.label.unique())):
        for rx, marker in [("hackrf", "o"), ("pluto", "^")]:
            m = ((meta.label == dev) & (meta.receiver == rx)).to_numpy()
            ax.scatter(E[m, 0], E[m, 1], s=8, marker=marker, color=f"C{i}", alpha=.6,
                       label=f"{dev} ({rx})")
    ax.set_xlabel("embedding dim 1")
    ax.set_ylabel("embedding dim 2")
    ax.set_title("Validation windows in the LDA embedding")
    ax.legend(fontsize=7, ncol=2, markerscale=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="../release", help="release folder with train/ val/ test/")
    ap.add_argument("--out", default=".", help="where to write the submission CSVs")
    ap.add_argument("--reject_rate", type=float, default=0.05,
                    help="share of known validation windows rejected as unknown (sets the threshold)")
    ap.add_argument("--holdout", help='device id (e.g. D03) or "all": leave-one-device-out evaluation')
    ap.add_argument("--aggregate", action="store_true", help="average embeddings over each transmission")
    ap.add_argument("--plot", type=Path, help="save a 2-D plot of the validation embeddings (PNG)")
    ap.add_argument("--events", type=Path, help="write one JSON line per test segment (sensor feed)")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    Xtr, mtr = load_split(data, "train")
    Xva, mva = load_split(data, "val")
    fs = float(mtr.fs.iloc[0])
    print(f"train {len(mtr)}  val {len(mva)} windows, computing features ...")
    Ftr, Fva = log_psd(Xtr, fs), log_psd(Xva, fs)

    def embed(lib, F, meta):
        E = lib.embed(F)
        return aggregate(E, meta) if a.aggregate else E

    if a.holdout:
        rows = {}
        for d in (sorted(mtr.label.unique()) if a.holdout == "all" else [a.holdout]):
            mask, sol = holdout_device(mtr, mva, d)
            lib = CentroidLibrary().fit(Ftr[mask], mtr.label.to_numpy()[mask])
            Eva = embed(lib, Fva, mva)
            known = (mva.label != d).to_numpy()
            tau = np.quantile(lib.nearest(Eva[known])[1], 1 - a.reject_rate)
            rows[f"holdout {d}"] = ev.score(predict(lib, Eva, mva, tau), sol)["overall"]
        res = pd.DataFrame(rows).T
        res.loc["mean"] = res.mean()
        print(ev.format_table(res.T.to_dict()))
        return

    lib = CentroidLibrary().fit(Ftr, mtr.label.to_numpy())
    Eva = embed(lib, Fva, mva)
    tau = float(np.quantile(lib.nearest(Eva)[1], 1 - a.reject_rate))
    if a.plot:
        plot(Eva, mva, a.plot)
    Xte, mte = load_split(data, "test")
    Ete = embed(lib, log_psd(Xte, fs), mte)
    if a.events:
        write_events(lib, Ete, mte, tau, a.events)
    sva = predict(lib, Eva, mva, tau)
    sva.to_csv(out / "submission_val.csv", index=False)
    predict(lib, Ete, mte, tau).to_csv(out / "submission_test.csv", index=False)
    print(f"distance threshold: {tau:.3f}")
    sol = data / "val" / "solution.csv"
    if sol.exists():
        print(ev.format_table(ev.score(sva, pd.read_csv(sol))))
    print(f"wrote {out / 'submission_test.csv'} -> upload it to the leaderboard")


if __name__ == "__main__":
    main()
