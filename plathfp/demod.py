"""FM demodulation helpers and the carrier offset of one window.

Three variants of the instantaneous frequency exist because three measurements were
developed separately and each was tuned with its own. They differ only in data type and
clean-up, but the differences reach the last digits of the features, so all three are
kept as they were:

    inst_freq          float64 when ``fs`` is a numpy float64 (per-window features)
    inst_freq_padded   float32, last sample repeated so the length matches the input
                       (coherent line spectrum over a whole segment)
    fmdemod            median removed and spikes clipped at +-6 kHz (harmonic pair search)
"""
from __future__ import annotations

import numpy as np

NPERSEG = 4096
GATE = 0.3                      # envelope CV above this: noise only, no carrier


def inst_freq(z: np.ndarray, fs: float) -> np.ndarray:
    """Instantaneous frequency in Hz, one sample shorter than ``z``."""
    return np.angle(z[1:] * np.conj(z[:-1])) * fs / (2 * np.pi)


def inst_freq_padded(z: np.ndarray, fs: float) -> np.ndarray:
    """Instantaneous frequency in Hz as float32, last sample repeated."""
    d = z[1:] * np.conj(z[:-1])
    f = (fs / (2 * np.pi)) * np.angle(d).astype(np.float32)
    return np.r_[f, f[-1]]


def fmdemod(z: np.ndarray, fs: float) -> np.ndarray:
    """FM demodulation of one window, median removed, spikes clipped at +-6 kHz."""
    f = np.angle(z[1:] * np.conj(z[:-1])) * fs / (2 * np.pi)
    return np.clip(f - np.median(f), -6000, 6000)




def window_cfo(z: np.ndarray, fs: np.float64) -> float:
    """Carrier offset of one window in Hz.

    The median instantaneous frequency over the samples whose envelope is above a
    quarter of the median envelope, so fades do not pull the estimate. NaN if fewer than
    two FFT lengths of signal remain.
    """
    a = np.abs(z)
    thr = 0.25 * np.median(a[a > 0]) if np.any(a > 0) else 0.0
    valid = a > thr
    f = inst_freq(z, fs)
    v = valid[1:] & valid[:-1]
    if v.sum() < NPERSEG * 2:
        return np.nan
    return np.median(f[v])
