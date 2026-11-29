"""Marker class of a segment: which kind of radio it can be at all.

    tone123   CTCSS 123.0 Hz with more than 1000 Hz deviation   (the setting of D05)
    tone114   CTCSS 114.8 Hz with 200-600 Hz deviation          (the setting of D01 and D04)
    comb70    sub-audio comb, a line below 80 Hz with harmonics (never seen in training)
    spur      the D02 line near 3976 Hz
    weakline  a trace of that line below 1 Hz deviation
    plain     none of these

``markers`` is the first version. It reads the line from the coarse segment spectrum
and, on the HackRF at 446 MHz, from a line 68.58 kHz off the carrier. It is applied to
the training segments, where it tells the library which class each radio has.

``markers_v5`` is what the decisions on test data use. It keeps the tone and comb
classes from ``markers`` (settings and the comb look the same on both receivers) and
replaces the line test by the coherent reading in Hz. The 68.58 kHz line is ignored: it
comes from the receiver and marked the wrong segments at the later session.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .lines import line_markers


def markers(X: pd.DataFrame) -> pd.Series:
    """Marker class per segment: tone123, tone114, comb70, spur, plain."""
    cls = pd.Series("plain", index=X.index)
    cls[(X.sub_fm_rel_db > 10) & (X.sub_f < 80)] = "comb70"
    at446 = X.domain.str.contains("446")
    spur = np.where(X.receiver == "pluto", X.sp3976 > 12,
                    np.where(at446, X.am68k > 6, X.sp3976 > 8))
    cls[spur & (cls == "plain")] = "spur"
    cls[((X.ct_f - 114.8).abs() < 2) & (X.ct_dev_hz > 200) & (X.ct_dev_hz < 600)] = "tone114"
    cls[((X.ct_f - 123.0).abs() < 2) & (X.ct_dev_hz > 1000)] = "tone123"
    return cls


def markers_v5(X: pd.DataFrame, pair_s: pd.Series | None = None, welch_pluto446: bool = True,
               hk446_am68k: bool = False) -> pd.Series:
    """Marker class per test segment: tone123, tone114, comb70, spur, weakline, plain.

    Args:
        X: segment table with the ``markers`` class in column mk and the coherent line reading.
        pair_s: harmonic pair strength per segment, or None to use the line gate alone.
        welch_pluto446: also accept the coarse line reading (more than 12 dB) on the
            Pluto at 446 MHz, where it was learned.
        hk446_am68k: accept the HackRF 68.58 kHz line at 446 MHz. Off for test data; it
            exists to measure on training data what dropping that line costs.
    """
    mk = X.mk.to_numpy().astype(object).copy()
    lm = line_markers(X, pair_s)
    tone = np.isin(mk, ["tone123", "tone114"])
    comb = mk == "comb70"
    spur = lm.line.to_numpy() & ~tone & ~comb
    if welch_pluto446:
        spur |= (X.receiver == "pluto").to_numpy() & X.at446.to_numpy() & (X.sp3976.to_numpy() > 12) & ~tone & ~comb
    if hk446_am68k:
        spur |= (X.receiver == "hackrf").to_numpy() & X.at446.to_numpy() & (X.am68k.to_numpy() > 6) & ~tone & ~comb
    out = np.where(tone, mk, np.where(comb, "comb70", np.where(spur, "spur", np.where(lm.weak.to_numpy(), "weakline", "plain"))))
    return pd.Series(out.astype(object), index=X.index)
