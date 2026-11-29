"""Augmentation: simulate changed recording conditions on the real recordings.

The training data comes from one session, one site and one frequency. These functions
change what the channel and the receiver do to a signal and leave the transmitter's own
imperfections in place, so a model can learn which properties survive a change of
conditions. They create new conditions, not new radios.

    from load import load_split, to_complex
    from augment import random_conditions
    X, meta = load_split("../release", "train")
    z = to_complex(X[:64])                                 # (64, L) complex64
    za = random_conditions(z, fs=float(meta.fs.iloc[0]), rng=0)

All functions take complex baseband with time on the last axis, shape (L,) or (N, L), and
return complex64 of the same shape. Work in batches: 256 windows are about 200 MB.

    frequency_shift     carrier offset and drift (oscillators of transmitter and receiver)
    fading              slow changes of level and phase (movement, multipath)
    receiver_response   smooth random gain and phase ripple over frequency (front-end, filters)
    iq_imbalance        gain and phase mismatch between the receiver's I and Q branch
    add_noise           white noise for a chosen signal-to-noise ratio
    add_spur            narrow spurious tone, e.g. local-oscillator leakage of the receiver
    quantise            ADC resolution (HackRF: 8 bit, Pluto: 12 bit)
    random_crop         random excerpt, e.g. to train on short slices
    random_conditions   all of the above with random parameters

Think before you shift the carrier: the offset is an oscillator property of the radio, but
it drifts and every receiver adds its own. ``frequency_shift`` removes it as a shortcut.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft


def _rng(rng) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _per_window(v, z: np.ndarray) -> np.ndarray:
    """Scalar or one value per window -> array that broadcasts against z."""
    v = np.asarray(v, dtype=np.float64)
    return v[..., None] if v.ndim else v


def frequency_shift(z: np.ndarray, fs: float, offset_hz, drift_hz_per_s=0.0) -> np.ndarray:
    """Shift the carrier by ``offset_hz``, optionally drifting linearly over the window.

    Args:
        offset_hz, drift_hz_per_s: scalar, or one value per window for input of shape (N, L).
    """
    t = np.arange(z.shape[-1]) / fs
    phase = _per_window(offset_hz, z) * t + 0.5 * _per_window(drift_hz_per_s, z) * t ** 2
    return (z * np.exp(2j * np.pi * phase)).astype(np.complex64)


def fading(z: np.ndarray, fs: float, doppler_hz: float = 2.0, k_db: float = 6.0, rng=None) -> np.ndarray:
    """Flat fading: multiply each window by a slowly varying complex gain.

    At 200 kS/s typical delay spreads are far below one sample, so multipath acts on this
    narrow channel as one gain that changes in time. The mean power stays the same.

    Args:
        doppler_hz: how fast the gain changes (2 Hz: someone walking with the radio).
        k_db: power of the direct path relative to the scattered paths (Rician K factor).
            Large values mean almost no fading, -inf dB would be Rayleigh fading.
    """
    rng = _rng(rng)
    L = z.shape[-1]
    lead = z.shape[:-1]
    knots = max(4, int(np.ceil(L / fs * doppler_hz * 4)) + 3)            # 4 support points per fade
    g = rng.standard_normal((*lead, knots)) + 1j * rng.standard_normal((*lead, knots))
    xi = np.linspace(0, knots - 1, L)
    i0 = np.minimum(xi.astype(int), knots - 2)
    w = (xi - i0).astype(np.float32)
    scat = g[..., i0] * (1 - w) + g[..., i0 + 1] * w                     # linear interpolation
    scat /= np.sqrt(np.mean(np.abs(scat) ** 2, axis=-1, keepdims=True))
    k = 10 ** (k_db / 10)
    los = np.exp(2j * np.pi * rng.random((*lead, 1)))
    gain = (np.sqrt(k) * los + scat) / np.sqrt(k + 1)
    return (z * gain).astype(np.complex64)


def receiver_response(z: np.ndarray, ripple_db: float = 1.5, phase_rad: float = 0.15,
                      n_knots: int = 8, rng=None) -> np.ndarray:
    """Apply a smooth random frequency response, as a different front-end would.

    One response is drawn per call and applied to all windows, like one virtual receiver.
    Call it per batch or per transmission to get several receivers.

    Args:
        ripple_db: standard deviation of the gain over frequency.
        phase_rad: standard deviation of the phase over frequency.
        n_knots: number of support points across the band; more points give faster ripple.
    """
    rng = _rng(rng)
    L = z.shape[-1]
    f = np.linspace(0, n_knots - 1, L)
    gain_db = np.interp(f, np.arange(n_knots), rng.standard_normal(n_knots) * ripple_db)
    phase = np.interp(f, np.arange(n_knots), rng.standard_normal(n_knots) * phase_rad)
    h = sfft.ifftshift(10 ** (gain_db / 20) * np.exp(1j * phase)).astype(np.complex64)   # DC first
    return sfft.ifft(sfft.fft(z, axis=-1) * h, axis=-1).astype(np.complex64)


def iq_imbalance(z: np.ndarray, gain_db: float = 0.3, phase_deg: float = 2.0) -> np.ndarray:
    """Receiver I/Q imbalance: the Q branch gets a gain error and a phase error."""
    g, phi = 10 ** (gain_db / 20), np.deg2rad(phase_deg)
    return (z.real + 1j * g * (z.imag * np.cos(phi) + z.real * np.sin(phi))).astype(np.complex64)


def add_noise(z: np.ndarray, snr_db, rng=None) -> np.ndarray:
    """Add white Gaussian noise so that each window has the given SNR.

    The SNR counts noise over the whole sampled bandwidth. Inside the 12.5 kHz channel it
    is about 12 dB better at 200 kS/s.

    Args:
        snr_db: scalar, or one value per window.
    """
    rng = _rng(rng)
    p = np.mean(np.abs(z) ** 2, axis=-1, keepdims=True)
    sigma = np.sqrt(p / 2 * 10 ** (-_per_window(snr_db, z) / 10))
    n = rng.standard_normal(z.shape, dtype=np.float32) + 1j * rng.standard_normal(z.shape, dtype=np.float32)
    return (z + sigma * n).astype(np.complex64)


def add_spur(z: np.ndarray, fs: float, freq_hz: float, level_db: float = -30.0, rng=None) -> np.ndarray:
    """Add a spurious tone at ``freq_hz``, ``level_db`` relative to the signal power.

    Receivers leak their local oscillator; after mixing the channel to 0 Hz the leak sits
    at an offset that depends on how the receiver was tuned.
    """
    rng = _rng(rng)
    t = np.arange(z.shape[-1]) / fs
    a = np.sqrt(np.mean(np.abs(z) ** 2, axis=-1, keepdims=True)) * 10 ** (level_db / 20)
    tone = np.exp(2j * np.pi * (freq_hz * t + rng.random((*z.shape[:-1], 1))))
    return (z + a * tone).astype(np.complex64)


def quantise(z: np.ndarray, bits: int = 8, headroom_db: float = 6.0) -> np.ndarray:
    """Quantise I and Q to ``bits`` bits, with the peak ``headroom_db`` below full scale."""
    peak = np.max(np.maximum(np.abs(z.real), np.abs(z.imag)), axis=-1, keepdims=True) + 1e-12
    step = peak * 10 ** (headroom_db / 20) / 2 ** (bits - 1)
    return ((np.round(z.real / step) + 1j * np.round(z.imag / step)) * step).astype(np.complex64)


def random_crop(z: np.ndarray, n: int, rng=None) -> np.ndarray:
    """Cut ``n`` consecutive samples at a random position (one position per call)."""
    start = int(_rng(rng).integers(0, z.shape[-1] - n + 1))
    return np.ascontiguousarray(z[..., start:start + n]).astype(np.complex64)


def random_conditions(z: np.ndarray, fs: float, rng=None, max_offset_hz: float = 3000.0,
                      max_drift_hz_per_s: float = 20.0, snr_db: tuple = (20.0, 50.0),
                      ripple_db: float = 1.5, bits: tuple = (8, 12)) -> np.ndarray:
    """Put a batch of windows through one random channel and one random receiver.

    Per window: fading, carrier offset and drift, noise level. Per call: receiver frequency
    response, I/Q imbalance, spur and ADC resolution (one virtual receiver).

    Args:
        max_offset_hz, max_drift_hz_per_s: carrier offset and drift are drawn uniformly
            from plus/minus these values.
        snr_db: range of the SNR over the full bandwidth.
        ripple_db: gain ripple of the virtual receiver.
        bits: ADC resolutions to choose from.
    """
    rng = _rng(rng)
    lead = z.shape[:-1]
    z = fading(z, fs, doppler_hz=float(rng.uniform(0.5, 5)), k_db=float(rng.uniform(3, 15)), rng=rng)
    z = frequency_shift(z, fs, rng.uniform(-max_offset_hz, max_offset_hz, lead),
                        rng.uniform(-max_drift_hz_per_s, max_drift_hz_per_s, lead))
    z = receiver_response(z, ripple_db=ripple_db, rng=rng)
    z = iq_imbalance(z, gain_db=float(rng.normal(0, 0.2)), phase_deg=float(rng.normal(0, 1.5)))
    z = add_noise(z, rng.uniform(*snr_db, lead), rng=rng)
    z = add_spur(z, fs, freq_hz=float(rng.uniform(-0.4, 0.4) * fs), level_db=float(rng.uniform(-50, -25)), rng=rng)
    return quantise(z, bits=int(rng.choice(bits)))
