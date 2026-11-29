"""CTCSS tone of a segment, and the carrier wander of the segments that carry the 114.8 Hz tone.

The sub-audio tone is a menu setting, not hardware: two of the five radios (D01, D04)
were programmed with the same 114.8 Hz tone at about 357 Hz deviation, one (D05) with
123.0 Hz at about 1420 Hz, two with none. The tone therefore only narrows the choice.
For the two radios that share a setting the decision falls to the short-term carrier
wander, which ``wander_segment`` measures on a continuous track of the whole segment.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .carrier import track100, wander

WANDER_COLS = ["receiver", "onset", "chain", "cfo", "slope", "w13", "w38", "w820", "wander_g", "f_start", "f_end",
               "cov", "tone_f", "tone_dev"]


def tone_census(z: np.ndarray, fs: np.float64) -> tuple:
    """Strongest 60-260 Hz FM line (CTCSS) and its deviation in Hz."""
    f = np.angle(z[1:] * np.conj(z[:-1])) * fs / (2 * np.pi)
    sos = signal.butter(4, [60, 260], "bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, f)[::40]
    fs2 = fs / 40
    S = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 18))
    fr = np.fft.rfftfreq(1 << 18, 1 / fs2)
    sel = (fr > 60) & (fr < 260)
    k = np.argmax(S * sel)
    ft = fr[k]
    tt = np.arange(len(y)) / fs2
    dev = 2 * np.abs(np.mean(y * np.exp(-2j * np.pi * ft * tt)))
    return ft, dev


def wander_segment(z: np.ndarray, fs: np.float64, onset: bool) -> dict | None:
    """Carrier wander of a segment, if it carries the 114.8 Hz tone.

    The tone is read from windows 2-5 and must be within 0.6 Hz of 114.8 Hz with
    250-450 Hz deviation; otherwise None.

    Args:
        z: the 10 complex windows of the segment, in time order.
        fs: sample rate as numpy float64.
        onset: the segment contains a key-up.

    Returns:
        The ``carrier.wander`` values plus onset, tone_f and tone_dev, or None.
    """
    ft, dev = tone_census(z[2:6].ravel(), fs)
    if not (abs(ft - 114.8) < 0.6 and 250 < dev < 450):
        return None
    r = wander(track100(z.ravel(), fs), onset)
    if r is None:
        return None
    r.update(onset=onset, tone_f=round(ft, 2), tone_dev=round(dev, 1))
    return r
