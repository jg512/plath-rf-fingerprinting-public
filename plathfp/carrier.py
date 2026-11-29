"""The carrier over time: slow track, drift fit, short-term wander and carrier chains.

A handheld's crystal warms up while it transmits, so its carrier ramps by a few Hz per
second; the receivers' oscillators barely move within seconds. On top of the ramp the
carrier wanders by a fraction of a Hz at 1-20 Hz, and how much is a property of the
individual radio. Both are read from a low-passed track of the instantaneous frequency
(25 Hz corner: speech and the sub-audio tones start at 67 Hz).

Two tracks are used. ``track`` works per 0.5 s window and feeds the drift fit. The
wander needs ``track100`` over the whole 5 s segment in one piece: filtering each window
on its own leaves edge transients every 0.5 s that swamp the 1-20 Hz band.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from .io import segment_key

POINTS = 50
DRIFT_COLS = ["slope_ppb", "curv", "resid", "wander", "cfo_raw", "npts"]


def track(z: np.ndarray, fs: float) -> np.ndarray:
    """Carrier frequency (Hz) of one window at 100 Hz rate, NaN where the signal is faded."""
    a = np.abs(z)
    f = np.angle(z[1:] * np.conj(z[:-1])) * fs / (2 * np.pi)
    ok = (a[1:] > 0.3 * np.median(a)).astype(float)
    sos = signal.butter(4, 25, fs=fs, output="sos")
    num = signal.sosfiltfilt(sos, f * ok)
    den = signal.sosfiltfilt(sos, ok)
    step = len(f) // POINTS
    idx = np.arange(POINTS) * step + step // 2
    return np.where(den[idx] > 0.8, num[idx] / np.maximum(den[idx], 1e-9), np.nan)


def track100(z: np.ndarray, fs: np.float64) -> np.ndarray:
    """Continuous 100 Hz carrier track over a whole segment, NaN where the carrier fades."""
    a = np.abs(z)
    f = np.angle(z[1:] * np.conj(z[:-1])) * fs / (2 * np.pi)
    ok = (a[1:] > 0.3 * np.median(a)).astype(float)
    sos = signal.butter(4, 25, fs=fs, output="sos")
    num = signal.sosfiltfilt(sos, f * ok)
    den = signal.sosfiltfilt(sos, ok)
    step = int(round(fs / 100))
    idx = np.arange(len(f) // step) * step + step // 2
    return np.where(den[idx] > 0.8, num[idx] / np.maximum(den[idx], 1e-9), np.nan)


def wander(x: np.ndarray, onset: bool = False) -> dict | None:
    """Residual carrier wander of a 100 Hz track after a quadratic fit.

    Args:
        x: carrier track from track100.
        onset: the segment contains a key-up; its first second is left out.

    Returns:
        cfo, slope, w13, w38, w820 (Hz rms in 1-3, 3-8, 8-20 Hz), wander_g (their geometric
        mean), f_start and f_end (carrier extrapolated to the segment edges) and the coverage,
        or None with fewer than 2 s of usable track.
    """
    x = x.astype(float).copy()
    x[:15] = np.nan
    x[-15:] = np.nan
    if onset:
        x[:100] = np.nan      # key-up transient inflates the 8-20 Hz band
    t = np.arange(len(x)) / 100.0
    ok = np.isfinite(x)
    if ok.sum() < 200:
        return None
    med = np.nanmedian(x)
    ok &= np.abs(np.nan_to_num(x) - med) < 400
    p2 = np.polyfit(t[ok], x[ok], 2)
    p1 = np.polyfit(t[ok], x[ok], 1)
    r = np.where(ok, np.nan_to_num(x) - np.polyval(p2, t), 0.0)
    s = np.median(np.abs(r[ok])) * 1.4826 + 1e-6
    r = np.clip(r, -6 * s, 6 * s)
    w = np.hanning(len(r))
    F = np.fft.rfft(r * w)
    f = np.fft.rfftfreq(len(r), 0.01)
    P = np.abs(F) ** 2 / np.sum(w ** 2) * 2 / len(r)
    b = [np.sqrt(P[(f >= lo) & (f < hi)].sum()) for lo, hi in ((1, 3), (3, 8), (8, 20))]
    n = len(x)
    a_ = ok.copy()
    a_[115:] = False
    b_ = ok.copy()
    b_[:n - 115] = False
    st = np.polyval(np.polyfit(t[a_], x[a_], 1), 0.0) if a_.sum() > 30 else np.nan
    en = np.polyval(np.polyfit(t[b_], x[b_], 1), n / 100.0) if b_.sum() > 30 else np.nan
    return dict(cfo=med, slope=p1[0], w13=b[0], w38=b[1], w820=b[2], wander_g=float(np.exp(np.mean(np.log(b)))),
                f_start=st, f_end=en, cov=ok.mean())


def carrier_chains(R: pd.DataFrame) -> pd.Series:
    """Group segments of one receiver whose carriers continue each other.

    A segment B without a key-up continues segment A if B's carrier at its start is
    within 2.5 Hz of A's carrier at its end; pairs are taken greedily, smallest gap
    first. Chains are named H1, H2, ... on the HackRF and P1, P2, ... on the Pluto.

    This links separate test segments end to start. The pipeline uses it for one thing
    only: averaging the wander of the segments with the 114.8 Hz tone before the D01/D04
    choice (``rules.wander_decision``).

    Args:
        R: one row per segment with receiver, onset, f_start and f_end.

    Returns:
        Chain name per segment.
    """
    chain = {}
    for rx, g in R.groupby("receiver"):
        succ, pred = {}, {}
        cand = []
        for b in g.index:
            if g.loc[b, "onset"]:
                continue
            for a_ in g.index:
                if a_ == b:
                    continue
                gap = abs(g.loc[b, "f_start"] - g.loc[a_, "f_end"])
                if gap < 2.5:
                    cand.append((gap, a_, b))
        for gap, a_, b in sorted(cand):
            if a_ in succ or b in pred:
                continue
            succ[a_] = b
            pred[b] = a_
        for s in g.index:
            if s in pred:
                continue
            cid = f"{rx[0].upper()}{len([c for c in set(chain.values()) if c.startswith(rx[0].upper())]) + 1}"
            cur = s
            while cur is not None:
                chain[cur] = cid
                cur = succ.get(cur)
    return pd.Series(chain, dtype=object)


def drift_fit(g: pd.DataFrame, track: np.ndarray, cv: np.ndarray) -> list:
    """Robust quadratic fit of the carrier track of one segment.

    Args:
        g: metadata rows of the segment's windows.
        track: per-window carrier tracks of the split (rows aligned with the metadata).
        cv: envelope CV per window; windows above 0.3 carry no signal and are left out.

    Returns:
        The DRIFT_COLS values: slope and curvature (ppm/s, ppm/s^2), robust residual,
        standard deviation of the 1 s medians of the residual, median offset (all divided
        by the channel frequency in MHz) and the number of track points.
    """
    g = g.sort_values("window_start_s")
    ok = cv[g.index] < 0.3
    if ok.sum() < 2:
        ok[:] = True
    t = (g.window_start_s.to_numpy()[ok, None] + (np.arange(50) + 0.5) / 100).ravel()
    f = track[g.index.to_numpy()[ok]].ravel()
    v = np.isfinite(f)
    t, f = t[v], f[v]
    if len(t) < 20:
        return [np.nan] * 6
    fr = g.frequency_hz.iloc[0] / 1e6
    t0 = t - t.mean()
    A = np.c_[np.ones_like(t0), t0, t0 ** 2]
    w = np.ones_like(f)
    for _ in range(3):              # robust quadratic fit by iterative reweighting
        c, *_ = np.linalg.lstsq(A * w[:, None], f * w, rcond=None)
        r = f - A @ c
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        w = 1 / np.maximum(1, np.abs(r) / (2.5 * s))
    rb = pd.Series(r).groupby((t // 1).astype(int)).median()      # wander: std of 1 s medians
    return [c[1] / fr, c[2] / fr, s / fr, rb.std() / fr, np.median(f) / fr, len(t)]


def drift_segments(meta: pd.DataFrame, split: str, work: Path) -> pd.DataFrame:
    """Carrier drift per segment from the slow track of its signal windows."""
    track = np.load(work / f"drift_{split}.npy")
    cv = np.load(work / f"bank_{split}.npy")[:, -1]
    key = segment_key(meta, split)
    out = {k: drift_fit(g, track, cv) for k, g in meta.groupby(key.values)}
    return pd.DataFrame.from_dict(out, orient="index", columns=DRIFT_COLS)
