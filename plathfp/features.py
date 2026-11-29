"""The two stages that read raw I/Q.

Stage 1 (``run_split``) passes once over every window of a split and writes, into the
work folder:

    bank_{split}.npy    per window: 64-band FM/AM/coherence bank and the envelope CV
    fm_{split}.npz      per window: carrier offset in Hz
    drift_{split}.npy   per window: slow carrier track, 50 points
    iq_{split}.npz      per 5 s segment: median IQ, FM and AM spectra, 12.2 Hz bins

Stage 2 (``run_test_evidence``) reads the test segments once more, each as a whole, and
writes:

    lineseg_test.pkl    the D02 line as FM deviation in Hz from a coherent 0.2 Hz FFT
    pairs_test.pkl      the strongest line with a harmonic at exactly 2f
    wander_test.pkl     for 446 MHz segments with the 114.8 Hz tone: continuous carrier
                        wander and the carrier chain the segment belongs to

Numerical detail that matters for reproducing the submitted numbers: the per-window
features get the sample rate as a numpy float64, which makes NumPy promote the float32
phase to float64. The line and pair readings get a Python float (float32 stays
float32); the wander gets a numpy float64 again. The wander table is rounded to three
decimals because the submitted decisions were made from a table rounded that way.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import carrier
from .demod import window_cfo
from .io import open_X, segment_key, to_complex
from .lines import LINE_COLS, best_pair, coherent_peaks, line_segment
from .spectra import segment_spectra, window_bank, window_spectra
from .tones import WANDER_COLS, wander_segment


def _map(fn, items: list, workers: int):
    if workers <= 1:
        yield from map(fn, items)
        return
    with ProcessPoolExecutor(workers) as ex:
        yield from ex.map(fn, items, chunksize=1)


# ----------------------------------------------------------------------------- stage 1
def segment_features(job: dict) -> dict:
    """All window features and the median spectra of one segment (runs inside a worker)."""
    X = open_X(job["src"])
    zs = [to_complex(X[i]) for i in job["idx"]]
    fs = job["fs"]
    bank = np.stack([window_bank(z, f) for z, f in zip(zs, fs)])
    out = {"pos": job["pos"], "bank": bank,
           "cfo": np.array([window_cfo(z, f) for z, f in zip(zs, fs)]),
           "drift": np.stack([carrier.track(z, f) for z, f in zip(zs, fs)]),
           "spectra": segment_spectra([window_spectra(z, f) for z, f in zip(zs, fs)])}
    return out


def segment_jobs(data: Path, split: str, meta: pd.DataFrame) -> tuple[list, list]:
    """One job per segment, windows in time order. Also returns the segment keys."""
    src = str(Path(data) / split / "X.npy")
    key = segment_key(meta, split)
    out = []
    for k, g in meta.groupby(key, sort=False):
        g = g.sort_values("window_index")
        out.append({"src": src, "key": k, "idx": g.idx.to_numpy(), "pos": g.index.to_numpy(),
                    "fs": g.fs.to_numpy()})
    return out, list(key.unique())


def run_split(data: Path, split: str, meta: pd.DataFrame, work: Path, workers: int = 1) -> dict:
    """Compute and write all stage 1 files of one split. Returns counts for the log."""
    todo, keys = segment_jobs(data, split, meta)
    n = len(meta)
    bank = np.full((n, 193), np.nan, np.float32)
    cfo = np.full((n, 1), np.nan, np.float32)
    trk = np.full((n, carrier.POINTS), np.nan, np.float32)
    spectra = {}
    t0 = time.time()
    for i, (job, r) in enumerate(zip(todo, _map(segment_features, todo, workers))):
        bank[r["pos"]], cfo[r["pos"], 0], trk[r["pos"]] = r["bank"], r["cfo"], r["drift"]
        if r["spectra"] is not None:
            spectra[job["key"]] = r["spectra"]
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            print(f"  {split}: {i + 1}/{len(todo)} segments, {time.time() - t0:.0f} s", flush=True)
    np.save(work / f"bank_{split}.npy", bank)
    np.savez(work / f"fm_{split}.npz", F=cfo, names=np.array(["cfo_hz"]))
    np.save(work / f"drift_{split}.npy", trk)
    ks = [k for k in keys if k in spectra]
    np.savez(work / f"iq_{split}.npz", key=np.array(ks, dtype=str),
             **{n_: np.stack([spectra[k][j] for k in ks]).astype(np.float32) for j, n_ in enumerate(("S", "FM", "AM"))})
    return {"windows": n, "segments": len(todo), "with_spectra": len(ks)}


# ----------------------------------------------------------------------------- stage 2
def segment_evidence(job: dict) -> dict:
    """Line, harmonic pair and wander of one test segment (runs inside a worker)."""
    X = open_X(job["src"])
    z = to_complex(X[np.asarray(job["idx"])])
    out = {"tid": job["tid"], "line": line_segment(z, float(job["fs"]), job["tid"])}
    out["pair"] = best_pair(coherent_peaks(list(z), float(job["fs"]))) if len(z) >= 8 else (np.nan, 0.0)
    out["wander"] = None
    if job["at446"] and len(z) == 10:
        out["wander"] = wander_segment(z, np.float64(job["fs"]), job["onset"])
    return out


def evidence_jobs(data: Path, meta: pd.DataFrame) -> list:
    """One job per test segment, windows in time order, in transmission_id order."""
    src = str(Path(data) / "test" / "X.npy")
    out = []
    for tid, g in meta.groupby("transmission_id"):
        g = g.sort_values("window_index")
        out.append({"src": src, "tid": tid, "idx": g.idx.to_numpy(), "fs": g.fs.iloc[0],
                    "at446": bool(g.frequency_hz.iloc[0] > 400e6), "onset": bool(g.contains_onset.any()),
                    "receiver": g.receiver.iloc[0]})
    return out


def run_test_evidence(data: Path, meta: pd.DataFrame, work: Path, workers: int = 1) -> dict:
    """Measure every test segment and write lineseg_test.pkl, pairs_test.pkl and wander_test.pkl.

    Args:
        data: release folder.
        meta: test metadata (optionally reduced by --limit).
        work: work folder.
        workers: processes; the output does not depend on it.

    Returns:
        Counts for the manifest.
    """
    todo = evidence_jobs(data, meta)
    rx = {j["tid"]: j["receiver"] for j in todo}
    lines, pairs, wrows = [], {}, {}
    t0 = time.time()
    for i, r in enumerate(_map(segment_evidence, todo, workers)):
        if r["line"] is not None:
            lines.append(r["line"])
        pairs[r["tid"]] = r["pair"]
        if r["wander"] is not None:
            wrows[r["tid"]] = r["wander"] | {"receiver": rx[r["tid"]]}
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            print(f"  test evidence: {i + 1}/{len(todo)} segments, {time.time() - t0:.0f} s", flush=True)
    S = pd.DataFrame(lines).set_index("key") if lines else pd.DataFrame(columns=LINE_COLS)
    S.to_pickle(work / "lineseg_test.pkl")
    P = pd.DataFrame.from_dict(pairs, orient="index", columns=["pair_f", "pair_s"]).rename_axis("seg")
    P.to_pickle(work / "pairs_test.pkl")
    R = pd.DataFrame.from_dict(wrows, orient="index").rename_axis("seg")
    if len(R):
        R["chain"] = carrier.carrier_chains(R)
        R = R[WANDER_COLS].round(3)
    else:
        R = pd.DataFrame(columns=WANDER_COLS).rename_axis("seg")
    R.to_pickle(work / "wander_test.pkl")
    return {"segments": len(todo), "lineseg": len(S), "pairs_positive": int((P.pair_s > 0).sum()),
            "tone114_wander": len(R), "seconds_per_segment": round((time.time() - t0) / max(len(todo), 1), 2)}
