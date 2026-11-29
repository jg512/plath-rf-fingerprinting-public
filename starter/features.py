"""Hand-crafted features shared by the two baselines.

These are deliberately simple. They are a starting point, not a recommendation.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from load import to_complex


def log_psd(X: np.ndarray, fs: float, nperseg: int = 512, batch: int = 256) -> np.ndarray:
    """Averaged log power spectrum (Welch) of each window.

    Args:
        X: int16 I/Q windows, shape (N, L, 2), e.g. from ``load_split``, or complex
            windows, shape (N, L), e.g. from ``augment``.
        fs: sample rate in Hz (``meta.fs``).
        nperseg: FFT length; the result has this many frequency bins.
        batch: windows processed at once (bounds memory use).

    Returns:
        float32 array (N, nperseg): power in dB, two-sided, DC in the centre bin.
    """
    out = []
    for i in range(0, len(X), batch):
        z = X[i:i + batch] if np.iscomplexobj(X) else to_complex(X[i:i + batch])
        _, P = signal.welch(z, fs=fs, nperseg=nperseg, return_onesided=False, axis=-1)
        out.append(10 * np.log10(np.fft.fftshift(P, axes=-1) + 1e-12))
    return np.concatenate(out).astype(np.float32)
