"""Naive baseline for the PLATH RF fingerprinting challenge.

What a typical first attempt looks like:
  * feature  = averaged log power spectrum of each 0.5 s window (Welch, 512 bins)
  * model    = multinomial logistic regression over the known devices
  * open set = reject if the highest class probability is below a threshold chosen so
               that 5 % of the (known-only) validation windows are rejected

It is fast (CPU, about a minute) and deliberately simple: it happily learns carrier
frequency offset, noise floor / SNR and receiver characteristics, which is exactly
what breaks under changed conditions. Your job is to beat it there.

Usage
    python baseline.py --data ../release --out .
        trains on train, writes submission_val.csv + submission_test.csv,
        prints validation metrics (closed-set only: val has no unknown devices)
    python baseline.py --data ../release --holdout D03
    python baseline.py --data ../release --holdout all
        leave-one-device-out: treats one (or each) known device as unseen and
        reports open-set metrics on val, without writing a submission
    python baseline.py --data ../release --holdout_receiver pluto
        trains without one receiver and reports accuracy on val for the unseen and
        the seen receiver: a local stand-in for changed conditions
    add --augment 4 to any of these to train on 4 extra copies of every window with
    simulated channel and receiver conditions (see augment.py)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import evaluate as ev
from augment import random_conditions
from features import log_psd
from load import holdout_device, holdout_receiver, load_split, to_complex


def train(F: np.ndarray, y: np.ndarray) -> Pipeline:
    """Standardise features, then multinomial logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)).fit(F, y)


def augmented(X: np.ndarray, y: np.ndarray, fs: float, copies: int, batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Features and labels of ``copies`` augmented versions of every window in X."""
    rng = np.random.default_rng(0)
    F = [log_psd(random_conditions(to_complex(X[i:i + batch]), fs, rng=rng), fs)
         for _ in range(copies) for i in range(0, len(X), batch)]
    return np.concatenate(F), np.tile(np.asarray(y), copies)


def run_holdout_receiver(receiver: str, Ftr, ytr, mtr, Fva, mva) -> None:
    """Train without one receiver; closed-set accuracy on val for the unseen and the seen receiver."""
    tr, unseen = holdout_receiver(mtr, mva, receiver)
    keep = np.tile(tr, len(Ftr) // len(mtr))             # augmented copies follow their original window
    clf = train(Ftr[keep], ytr[keep])
    hit = clf.predict(Fva) == mva.label.to_numpy()
    print(f"trained without {receiver}: accuracy on val {hit[unseen].mean():.3f} for {receiver} (unseen), "
          f"{hit[~unseen].mean():.3f} for the receiver seen in training; chance is {1 / len(clf.classes_):.3f}")


def submission(meta: pd.DataFrame, P: np.ndarray, classes: np.ndarray, tau: float) -> pd.DataFrame:
    """Predict the most likely device, or "unknown" if its probability is below tau."""
    pred = np.where(P.max(1) >= tau, classes[P.argmax(1)], ev.UNKNOWN)
    return pd.DataFrame({"example_id": meta.example_id, "pred": pred, "unknown_score": 1 - P.max(1)})


def run_holdout(devices: list[str], Ftr, ytr, mtr, Fva, mva, reject_rate: float) -> None:
    """Leave-one-device-out on train/val: open-set metrics for each held-out device."""
    rows = {}
    for d in devices:
        mask, sol = holdout_device(mtr, mva, d)
        mask = np.tile(mask, len(Ftr) // len(mtr))        # augmented copies follow their original window
        clf = train(Ftr[mask], ytr[mask])
        P = clf.predict_proba(Fva)
        known = (mva.label != d).to_numpy()
        tau = np.quantile(P[known].max(1), reject_rate)    # calibrated on known windows only
        rows[f"holdout {d}"] = ev.score(submission(mva, P, clf.classes_, tau), sol)["overall"]
    res = pd.DataFrame(rows).T
    res.loc["mean"] = res.mean()
    print(ev.format_table(res.T.to_dict()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="../release", help="release folder with train/ val/ test/")
    ap.add_argument("--out", default=".", help="where to write the submission CSVs")
    ap.add_argument("--reject_rate", type=float, default=0.05,
                    help="share of known validation windows rejected as unknown (sets the threshold)")
    ap.add_argument("--holdout", help='device id (e.g. D03) or "all": leave-one-device-out evaluation')
    ap.add_argument("--holdout_receiver", choices=["hackrf", "pluto"],
                    help="train without this receiver and report accuracy on it")
    ap.add_argument("--augment", type=int, default=0, metavar="N",
                    help="also train on N augmented copies of every training window (default 0)")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)

    Xtr, mtr = load_split(data, "train")
    Xva, mva = load_split(data, "val")
    fs = float(mtr.fs.iloc[0])
    print(f"train {len(mtr)}  val {len(mva)} windows, computing features ...")
    Ftr, Fva = log_psd(Xtr, fs), log_psd(Xva, fs)
    ytr = mtr.label.to_numpy()
    if a.augment:
        print(f"adding {a.augment} augmented {'copy' if a.augment == 1 else 'copies'} of the training windows ...")
        Fa, ya = augmented(Xtr, ytr, fs, a.augment)
        Ftr, ytr = np.concatenate([Ftr, Fa]), np.concatenate([ytr, ya])

    if a.holdout_receiver:
        run_holdout_receiver(a.holdout_receiver, Ftr, ytr, mtr, Fva, mva)
        return
    if a.holdout:
        devices = sorted(mtr.label.unique()) if a.holdout == "all" else [a.holdout]
        run_holdout(devices, Ftr, ytr, mtr, Fva, mva, a.reject_rate)
        return

    Xte, mte = load_split(data, "test")
    Fte = log_psd(Xte, fs)
    clf = train(Ftr, ytr)
    Pva, Pte = clf.predict_proba(Fva), clf.predict_proba(Fte)
    tau = float(np.quantile(Pva.max(1), a.reject_rate))
    out.mkdir(parents=True, exist_ok=True)
    sva = submission(mva, Pva, clf.classes_, tau)
    sva.to_csv(out / "submission_val.csv", index=False)
    submission(mte, Pte, clf.classes_, tau).to_csv(out / "submission_test.csv", index=False)
    print(f"threshold on max probability: {tau:.3f}")
    sol = data / "val" / "solution.csv"
    if sol.exists():
        print(ev.format_table(ev.score(sva, pd.read_csv(sol))))
    print(f"wrote {out / 'submission_test.csv'} -> upload it to the leaderboard")


if __name__ == "__main__":
    main()
