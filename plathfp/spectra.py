"""Spectra of one window and of one 5 s segment.

Per window a "band bank" is kept: the power spectrum of the demodulated FM signal, of
the envelope and their coherence, each reduced to 64 log-spaced bands from 10 Hz to
90 kHz, followed by the envelope CV (193 values). Per segment the median spectra of
its signal windows are kept at 12.2 Hz resolution: the I/Q spectrum with the carrier
moved to zero, the FM spectrum and the envelope (AM) spectrum.

A window whose envelope CV is above ``demod.GATE`` holds noise only (a steady carrier
has a CV near 0, complex noise 0.52) and is left out of the segment spectra.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .demod import GATE

BANK_EDGES = np.geomspace(10, 90000, 65)
BAND_LO, BAND_HI = BANK_EDGES[:-1], BANK_EDGES[1:]
BANK_COLUMNS = ([f"F{int(x)}" for x in BAND_LO] + [f"A{int(x)}" for x in BAND_LO]
                + [f"C{int(x)}" for x in BAND_LO] + ["cv"])
NP_IQ = 2 ** 14


def _bands(fr: np.ndarray, P: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(fr, BANK_EDGES)
    out = [P[a:max(b, a + 1)].mean() for a, b in zip(idx[:-1], idx[1:])]
    return 10 * np.log10(np.array(out) + 1e-30)


def window_bank(z: np.ndarray, fs: np.float64) -> np.ndarray:
    """FM PSD, envelope PSD and FM/AM coherence in 64 log bands, then the envelope CV."""
    a = np.abs(z)
    cv = a.std() / a.mean()
    f = np.angle(z[1:] * np.conj(z[:-1])) * fs / 2 / np.pi
    f -= np.median(f)
    am = a[1:] / a.mean() - 1
    fr, pf = signal.welch(f, fs=fs, nperseg=8192)
    _, pa = signal.welch(am, fs=fs, nperseg=8192)
    _, coh = signal.coherence(f, am, fs=fs, nperseg=8192)
    return np.r_[_bands(fr, pf), _bands(fr, pa), _bands(fr, coh + 1e-6), cv]


def window_spectra(z: np.ndarray, fs: np.float64) -> tuple | None:
    """IQ (carrier removed, power normalised), FM and AM Welch PSDs of one signal window.

    Returns None for a noise-only window.
    """
    a = np.abs(z)
    if a.std() / a.mean() > GATE:
        return None
    f = np.angle(z[1:] * np.conj(z[:-1]))
    c = np.median(f)
    zz = z * np.exp(-1j * c * np.arange(len(z)))
    zz /= np.sqrt(np.mean(np.abs(zz) ** 2))
    _, P = signal.welch(zz, fs=fs, nperseg=NP_IQ, return_onesided=False)
    fd = (f - c) * fs / 2 / np.pi
    _, Q = signal.welch(fd, fs=fs, nperseg=NP_IQ)
    _, R = signal.welch(a / a.mean(), fs=fs, nperseg=NP_IQ)
    return np.fft.fftshift(P), Q, R


def segment_spectra(per_window: list) -> tuple | None:
    """Median over the signal windows, in dB. None if the segment has no signal window."""
    ok = [s for s in per_window if s is not None]
    if not ok:
        return None
    return tuple(10 * np.log10(np.median(v, 0) + 1e-30) for v in zip(*ok))
