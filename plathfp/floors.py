"""Noise floors of the FM spectrum while the radio idles.

Two readings per segment, both in dB:

Idle floors (b4k, b9k, b17k): band means of the FM spectrum over the quietest half of
the signal windows, i.e. the ones with the least speech. They come from the per-window
band bank. Additive receiver noise enters FM and AM alike, and its share in the
instantaneous-frequency PSD is f^2 times the envelope PSD, so
    F_tx(f) = 10 log10( 10^(F/10) - f^2 10^(A/10) )
estimates the transmitter's own FM noise (columns ending in _tx).

Notched floors (h4k, h9k, h17k, h30k): band medians of the segment's 12.2 Hz FM
spectrum after narrow lines (more than 8 dB above a 400 Hz running median) are cut out
with a +-50 Hz notch, so neither receiver spurs nor transmitter lines enter the floor.

Floors follow the signal-to-noise ratio and the receiver. The rules trust them only
where they were learned: on the Pluto at 446 MHz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, median_filter

from .io import segment_key
from .spectra import BAND_HI, BAND_LO

BAND_CENTRE = np.sqrt(BAND_LO * BAND_HI)
IDLE_BANDS = {"b1k": (300, 3000), "b4k": (4000, 6500), "b9k": (8000, 12000), "b17k": (15000, 20000),
              "b30k": (25000, 35000), "b48k": (38000, 59000), "b70k": (60000, 85000)}
FLOORS = ["b4k", "b9k", "b17k"]       # 38-59 kHz band dropped: it moves with SNR

SPECTRUM_HZ = np.arange(8193) * 200000 / 16384
NOTCHED_BANDS = {"h4k": (4000, 6500), "h9k": (8000, 12000), "h17k": (15000, 20000), "h30k": (25000, 35000)}
HF = ["h4k", "h9k", "h17k", "h30k"]


def band_index(lo, hi):
    """Indices of the bank bands that lie fully inside [lo, hi] Hz."""
    return np.where((BAND_LO >= lo) & (BAND_HI <= hi))[0]


def idle_windows(meta: pd.DataFrame, split: str, work: Path) -> pd.DataFrame:
    """Per-window speech level and FM floors from the band bank of one split."""
    B = np.load(work / f"bank_{split}.npy")
    F, A = B[:, :64], B[:, 64:128]
    out = {"cv": B[:, -1], "speech": F[:, band_index(300, 3000)].mean(1)}
    Ftx = 10 * np.log10(np.maximum(10 ** (F / 10) - BAND_CENTRE[None, :] ** 2 * 10 ** (A / 10), 1e-3))
    for n, (lo, hi) in IDLE_BANDS.items():
        s = band_index(lo, hi)
        out[n], out[n + "_tx"], out[n + "_am"] = F[:, s].mean(1), Ftx[:, s].mean(1), A[:, s].mean(1)
    W = pd.DataFrame(out, index=meta.index)
    W["key"] = segment_key(meta, split)
    W["receiver"] = meta.receiver
    if "label" in meta:
        W["label"], W["run"] = meta.label, meta.run.astype(int)
    return W


def idle_segments(W: pd.DataFrame, quiet: float = 0.5) -> pd.DataFrame:
    """Median of the quietest share of signal windows per segment."""
    sig = W[W.cv < 0.3]
    thr = sig.groupby("key").speech.transform(lambda x: np.quantile(x, quiet))
    q = sig[sig.speech <= thr]
    num = q.select_dtypes("number").columns
    S = q.groupby("key")[list(num)].median()
    S["n_quiet"] = q.groupby("key").size()
    S["receiver"] = q.groupby("key").receiver.first()
    if "label" in q:
        S["label"] = q.groupby("key").label.first()
    return S


def notched_floors(work: Path, split: str, thresh: float = 8.0, halfwidth: int = 4) -> pd.DataFrame:
    """Notched FM floors per segment from work/iq_{split}.npz.

    Per band: the floor with lines removed, the plain median (_raw) and the number of
    line bins (_nl).
    """
    d = np.load(Path(work) / f"iq_{split}.npz")
    FM = d["FM"].astype(float)
    base = median_filter(FM, size=(1, 33), mode="nearest")          # 400 Hz running median
    line = (FM - base) > thresh
    k = np.ones((1, 2 * halfwidth + 1), bool)
    mask = binary_dilation(line, structure=k)
    out = {}
    for n, (lo, hi) in NOTCHED_BANDS.items():
        s = (SPECTRUM_HZ >= lo) & (SPECTRUM_HZ < hi)
        X = np.where(mask[:, s], np.nan, FM[:, s])
        out[n] = np.nanmedian(X, 1)
        out[n + "_raw"] = np.median(FM[:, s], 1)
        out[n + "_nl"] = line[:, s].sum(1)
    return pd.DataFrame(out, index=d["key"])


def floor_sig(G: pd.DataFrame) -> dict:
    """Notched floor signature per device from its Pluto segments: (median, spread >= 0.3 dB)."""
    out = {}
    for d, g in G[G.receiver == "pluto"].groupby("label"):
        out[d] = (g[HF].median().to_numpy(), np.maximum(g[HF].std().to_numpy(), 0.3))
    return out


def floor_dist(X: pd.DataFrame, sig: dict, dev: np.ndarray) -> np.ndarray:
    """Rms z distance of each segment's notched floors to the signature of device ``dev[k]``."""
    F = X[HF].to_numpy()
    d = np.full(len(X), np.nan)
    for k in range(len(X)):
        if dev[k] in sig and np.isfinite(F[k]).all():
            mu, sd = sig[dev[k]]
            d[k] = np.sqrt(np.mean(((F[k] - mu) / sd) ** 2))
    return d
