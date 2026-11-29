"""Stage 3: one table row per 5 s segment, built from the stage 1 files.

Writes into the work folder:
    driftseg_{split}.pkl   drift fit per segment: slope, curvature, residual, wander
    iqfeat_{split}.pkl     features of the median spectra (specfeatures.py)
    hifloor_{split}.pkl    notched FM floors (floors.py)
    segments_trainval.pkl  one row per labelled 5 s segment, everything joined
    segments_test.pkl      one row per test segment, with its marker class

A segment's window features are the medians over its signal windows (envelope CV below
0.3); a segment without any signal window keeps all its windows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import specfeatures
from .carrier import drift_segments
from .floors import FLOORS, idle_segments, idle_windows, notched_floors
from .lines import welch_lines
from .markers import markers
from .spectra import BANK_COLUMNS


def window_table(work: Path, split: str, meta: pd.DataFrame) -> pd.DataFrame:
    """Per-window band bank with carrier offset, domain (receiver_frequency) and frequency."""
    df = pd.DataFrame(np.load(work / f"bank_{split}.npy"), columns=BANK_COLUMNS)
    fm = np.load(work / f"fm_{split}.npz")
    df["cfo_hz"] = fm["F"][:, list(fm["names"]).index("cfo_hz")]
    df["domain"] = meta.receiver + "_" + meta.frequency_hz.astype(str)
    df["freq"] = meta.frequency_hz
    return df


def segment_medians(df: pd.DataFrame, key: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Median features per segment over signal windows; segments without any keep all."""
    sig = (df.cv < 0.3).to_numpy()
    has = pd.Series(sig).groupby(key).transform("any").to_numpy()
    use = sig | ~has
    num = df.drop(columns=["domain"])
    G = num[use].groupby(key[use]).median()
    G["domain"] = df[use].groupby(key[use]).domain.first()
    return G, use


def write_segment_files(metas: dict, work: Path) -> None:
    """driftseg, iqfeat and hifloor pickles for every split."""
    for split, meta in metas.items():
        if len(np.load(work / f"bank_{split}.npy", mmap_mode="r")) != len(meta):
            raise ValueError(f"{split}: stage 1 files do not match the metadata (different --limit?)")
        drift_segments(meta, split, work).to_pickle(work / f"driftseg_{split}.pkl")
        specfeatures.features(split, cache=work).to_pickle(work / f"iqfeat_{split}.pkl")
        notched_floors(work, split).to_pickle(work / f"hifloor_{split}.pkl")


def _trainval(metas: dict, work: Path) -> pd.DataFrame:
    """Labelled half: train and val segments with label, run and receiver."""
    df = pd.concat([window_table(work, s, metas[s]) for s in ("train", "val")], ignore_index=True)
    m = pd.concat([metas["train"], metas["val"]], ignore_index=True)
    key = (m.transmission_id + "_" + (m.window_index // 10).astype(str)).to_numpy()
    G, use = segment_medians(df, key)
    M = m[use].groupby(key[use]).first().loc[G.index]
    G = G.join(pd.concat([pd.read_pickle(work / f"driftseg_{s}.pkl") for s in ("train", "val")]))
    G = G.join(pd.concat([welch_lines(work, "train"), welch_lines(work, "val")]))
    G = G.join(pd.concat([pd.read_pickle(work / f"iqfeat_{s}.pkl") for s in ("train", "val")]))
    G["label"], G["run"], G["receiver"] = M.label, M.run.astype(int), M.receiver
    return G


def _test(meta: pd.DataFrame, work: Path) -> pd.DataFrame:
    """Test half: one row per test segment."""
    T, _ = segment_medians(window_table(work, "test", meta), meta.transmission_id.to_numpy())
    T = T.join(pd.read_pickle(work / "driftseg_test.pkl")).join(welch_lines(work, "test"))
    T = T.join(pd.read_pickle(work / "iqfeat_test.pkl"))
    T["receiver"] = T.domain.str.split("_").str[0]
    return T


def tables(metas: dict, work: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labelled segment table G (train+val) and test segment table T, markers included."""
    G, T = _trainval(metas, work), _test(metas["test"], work)
    for X in (G, T):
        X["slope"] = X.slope_ppb * 1000          # ppb/s
        X["speech"] = X.iq_bw20 > 1000
    W = pd.concat([idle_windows(metas[s], s, work) for s in ("train", "val")], ignore_index=True)
    G = G.join(idle_segments(W)[FLOORS])
    T = T.join(idle_segments(idle_windows(metas["test"], "test", work))[FLOORS])
    G["domain"] = G.receiver + "_446068750"     # all labelled data is from the 446 MHz session
    G["at446"] = True
    T["at446"] = T.domain.str.contains("446")
    for X in (G, T):
        X["lresid"] = np.log10(X.resid * 1e3)   # short-term carrier wander, log ppb
    G["mk"], T["mk"] = markers(G), markers(T)
    G = G.join(pd.concat([pd.read_pickle(work / f"hifloor_{s}.pkl") for s in ("train", "val")]))
    T = T.join(pd.read_pickle(work / "hifloor_test.pkl"))
    return G, T


def run(metas: dict, work: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 3 in full: segment files and both tables, written to the work folder."""
    work = Path(work)
    write_segment_files(metas, work)
    G, T = tables(metas, work)
    G.to_pickle(work / "segments_trainval.pkl")
    T.to_pickle(work / "segments_test.pkl")
    return G, T
