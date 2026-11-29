"""The narrow FM line near 3976 Hz that one of the five radios (D02) transmits.

The line is a private hardware trait: a free-running oscillator inside that radio
leaks into the modulation. It sits at 3976-3979 Hz with a harmonic at exactly twice
its frequency, is switched on about 0.5 s after key-up and off again about 20 s later.

Three readings exist, from coarse to fine:

    welch_lines     level over the local background in the segment's median spectrum
                    (12.2 Hz bins). Cheap, but a weak trace and a strong line look alike.
    line_segment    one coherent FFT over the whole 5 s segment (0.2 Hz bins). The peak
                    is reported as FM deviation in Hz, which separates the real line
                    (about 4 Hz) from sub-Hz traces that other radios show at the new site.
    best_pair       strongest line whose harmonic at exactly 2f is present as well.

``line_markers`` turns the fine readings into a yes/no per segment.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, signal
from scipy.ndimage import uniform_filter1d

from .demod import fmdemod, inst_freq_padded

WELCH_HZ = np.arange(8193) * 12.2070

LINE_COLS = ["transmission_id", "seg", "n_win", "line_dev_hz", "line_f_hz", "line_excess_db", "h2_dev_hz",
             "h2_f_hz", "h2_excess_db", "any_dev_hz", "any_f_hz", "any_excess_db", "cfo_hz"]

PAIR_THR = {"pluto": 12.0, "hackrf": 10.0}   # harmonic-confirmed line, dB over running median
LINE_EXC, LINE_DEV_MIN, LINE_DEV_MAX = 15.0, 1.0, 40.0
LINE_NOISE_MAX = 1.0                  # Hz per 0.2 Hz bin: dev / 10^(excess/20); noisier segments have no readable line
WEAK_EXC = 12.0


def welch_peak(P, f, f0, w=3, bg=(15, 60)):
    """Peak within ``w`` bins of ``f0`` minus the median of the bins ``bg`` away, per row of ``P`` (dB)."""
    i = np.argmin(np.abs(f - f0))
    s = P[:, i - w:i + w + 1].max(1)
    nb = np.r_[np.arange(i - bg[1], i - bg[0]), np.arange(i + bg[0], i + bg[1])]
    return s - np.median(P[:, nb], 1)


def welch_lines(work: Path, split: str) -> pd.DataFrame:
    """Line levels per segment from the median spectra in work/iq_{split}.npz.

    sp3976 and sp7953 are the FM line and its harmonic. am68k is a line 68.58 kHz off
    the carrier in the I/Q spectrum. It marked D02 on the HackRF in the training session
    but belongs to the receiver, not the radio (it shows up whenever the carrier offset
    falls into a certain window), so the rules do not use it on test data. It is still
    measured because the library takes each radio's marker class from its training
    segments, and for the HackRF recordings of D02 that class comes from this line.
    """
    d = np.load(Path(work) / f"iq_{split}.npz")
    FM, S = d["FM"], d["S"]
    fs2 = (np.arange(16384) - 8192) * 12.2070
    return pd.DataFrame({"sp3976": welch_peak(FM, WELCH_HZ, 3976), "sp7953": welch_peak(FM, WELCH_HZ, 7953),
                         "am68k": np.maximum(welch_peak(S, fs2, 68580), welch_peak(S, fs2, -68580))},
                        index=d["key"])


def peak_amp(P: np.ndarray, df: float, lo: float, hi: float, n: int, guard: float = 20.0,
             ref: tuple = (3900.0, 4050.0)) -> tuple:
    """Peak in [lo, hi] of a power spectrum as FM deviation in Hz, its frequency and its excess in dB.

    Args:
        P: power spectrum of the FM signal (rfft magnitude squared).
        df: bin width in Hz.
        lo, hi: search window in Hz.
        n: number of samples that went into the FFT.
        guard: half width in Hz kept out of the noise reference around the peak.
        ref: band in Hz whose median (outside the guard) is the noise reference.

    Returns:
        (deviation in Hz, peak frequency in Hz, excess in dB over the reference median).
    """
    i0, i1 = int(lo / df), int(hi / df) + 1
    seg = P[i0:i1]
    k = int(np.argmax(seg))
    pk = i0 + k
    w = max(1, int(round(0.6 / df)))
    amp = 2 * np.sqrt(P[pk - w:pk + w + 1].sum()) / n
    r0, r1 = int(ref[0] / df), int(ref[1] / df)
    g0, g1 = int((pk * df - guard) / df), int((pk * df + guard) / df) + 1
    refp = np.r_[P[r0:max(r0, g0)], P[min(r1, g1):r1]]
    exc = 10 * np.log10(seg[k] / np.median(refp)) if len(refp) else np.nan
    return float(amp), float(pk * df), float(exc)


def line_segment(z: np.ndarray, fs: float, tid: str) -> dict | None:
    """Coherent line reading of one test segment.

    Args:
        z: complex windows of the segment in time order, shape (windows, samples).
        fs: sample rate as a Python float.
        tid: segment id.

    Returns:
        One row with the LINE_COLS: the peak in 3965-3985 Hz (deviation, frequency,
        excess), the harmonic in 7930-7970 Hz, the peak in the wider 3955-3995 Hz window
        and the carrier offset; None if the segment has fewer than 6 windows.
    """
    L = z.shape[1]
    zz = z[0:10].reshape(-1)
    if len(zz) < 6 * L:
        return None
    f = inst_freq_padded(zz, fs)
    pw = np.abs(zz) ** 2
    psm = uniform_filter1d(pw.astype(np.float32), 400, mode="nearest")
    good = psm > 0.1 * np.median(psm)
    med = float(np.median(f[good])) if good.sum() > 1000 else float(np.median(f))
    f = np.where(good, f, med)
    n = len(f)
    F = np.fft.rfft((f - f.mean()).astype(np.float64))
    P = np.abs(F) ** 2
    df = fs / n
    a, fh, e = peak_amp(P, df, 3965, 3985, n)
    a7, f7, e7 = peak_amp(P, df, 7930, 7970, n, ref=(7800, 8100))
    aw, fw, ew = peak_amp(P, df, 3955, 3995, n)
    return dict(key=tid, transmission_id=tid, seg=0, n_win=int(zz.size // L), line_dev_hz=a, line_f_hz=fh,
                line_excess_db=e, h2_dev_hz=a7, h2_f_hz=f7, h2_excess_db=e7,
                any_dev_hz=aw, any_f_hz=fw, any_excess_db=ew, cfo_hz=med)


def coherent_peaks(zs: list, fs: float) -> list:
    """All lines of at least 10 dB in 3000-5000 Hz and 7000-10000 Hz of the coherent FM spectrum.

    Args:
        zs: complex windows of the segment in time order.
        fs: sample rate as a Python float.

    Returns:
        List of (frequency in Hz, excess in dB over a 400 Hz running median).
    """
    f = np.concatenate([fmdemod(z, fs) for z in zs])
    f -= f.mean()
    n = len(f)
    fr = np.fft.rfftfreq(n, 1 / fs)
    L = 10 * np.log10(np.abs(np.fft.rfft(f * np.hanning(n))) ** 2 + 1e-30)
    peaks = []
    for lo, hi in [(2800, 5200), (6800, 10200)]:
        sel = np.where((fr > lo) & (fr < hi))[0]
        Ls, frs = L[sel], fr[sel]
        ex = Ls - ndimage.median_filter(Ls, 2001)
        core = (frs > lo + 200) & (frs < hi - 200)
        pk, _ = signal.find_peaks(np.where(core, ex, -99), height=10, distance=5)
        for p in pk:
            peaks.append((frs[p], ex[p]))
    return peaks


def best_pair(peaks: list, lo: float = 3955, hi: float = 3995) -> tuple:
    """Strongest line in [lo, hi] whose harmonic at 2f is present.

    Args:
        peaks: (frequency, excess) list from coherent_peaks.
        lo, hi: window for the fundamental in Hz.

    Returns:
        (pair_f, pair_s): frequency of the fundamental and the smaller of the two excesses,
        (nan, 0.0) if there is no pair.
    """
    P = pd.DataFrame(peaks, columns=["f", "e"]) if peaks else pd.DataFrame({"f": [], "e": []})
    a = P[(P.f > lo) & (P.f < hi)]
    b = P[(P.f > 2 * lo - 1) & (P.f < 2 * hi + 1)]
    best = (np.nan, 0.0)
    for _, r in a.iterrows():
        m = b[np.abs(b.f - 2 * r.f) < 0.3]
        if len(m):
            s = min(r.e, m.e.max())
            if s > best[1]:
                best = (r.f, s)
    return best


def line_markers(X: pd.DataFrame, pair_s: pd.Series | None = None) -> pd.DataFrame:
    """Is the line present in each segment?

    line: the coherent peak has 1-40 Hz deviation, sits at least 15 dB over the local
    median and the local noise is at most 1 Hz per bin; or the deviation and noise
    conditions hold and the harmonic pair is strong enough for the receiver.
    weak: a peak above 12 dB with less than 1 Hz deviation (used for grouping only).
    """
    dev, exc = X.line_dev_hz.to_numpy(float), X.line_excess_db.to_numpy(float)
    noise = dev / 10 ** (np.nan_to_num(exc, nan=0.0) / 20)
    ok = np.isfinite(dev) & np.isfinite(exc) & (dev >= LINE_DEV_MIN) & (dev <= LINE_DEV_MAX) & (noise <= LINE_NOISE_MAX)
    line = ok & (exc >= LINE_EXC)
    if pair_s is not None:
        thr = np.array([PAIR_THR[r] for r in X.receiver])
        line |= ok & (np.nan_to_num(pair_s.to_numpy(float)) >= thr)
    weak = ~line & np.isfinite(exc) & (exc >= WEAK_EXC) & np.isfinite(dev) & (dev < LINE_DEV_MIN)
    return pd.DataFrame({"line": line, "weak": weak}, index=X.index)
