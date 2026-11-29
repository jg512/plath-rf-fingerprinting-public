"""Tests for the augmentation functions.

    python test_augment.py        (or: pytest test_augment.py)
"""
from __future__ import annotations

import numpy as np

import augment as au

FS = 200_000.0


def _tone(n_windows: int = 4, L: int = 20_000, f: float = 1000.0) -> np.ndarray:
    t = np.arange(L) / FS
    return np.tile(np.exp(2j * np.pi * f * t), (n_windows, 1)).astype(np.complex64)


def _peak_hz(z: np.ndarray) -> np.ndarray:
    S = np.abs(np.fft.fft(z, axis=-1))
    return np.fft.fftfreq(z.shape[-1], 1 / FS)[S.argmax(-1)]


def _power(z: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(z) ** 2, axis=-1)


def test_shape_and_dtype_are_kept():
    for z in (_tone(), _tone()[0]):
        for out in (au.frequency_shift(z, FS, 500.0), au.fading(z, FS, rng=0), au.receiver_response(z, rng=0),
                    au.iq_imbalance(z), au.add_noise(z, 20.0, rng=0), au.add_spur(z, FS, 3e4, rng=0),
                    au.quantise(z), au.random_conditions(z, FS, rng=0)):
            assert out.shape == z.shape and out.dtype == np.complex64
            assert np.isfinite(out).all()


def test_frequency_shift_moves_the_carrier():
    z = _tone()
    assert np.allclose(_peak_hz(au.frequency_shift(z, FS, 2000.0)), 3000.0, atol=FS / z.shape[-1])
    per_window = au.frequency_shift(z, FS, np.array([0.0, 1000.0, -500.0, 250.0]))
    assert np.allclose(_peak_hz(per_window), [1000.0, 2000.0, 500.0, 1250.0], atol=FS / z.shape[-1])


def test_noise_reaches_the_requested_snr():
    z = _tone(L=100_000)
    for snr in (10.0, 30.0):
        noise = au.add_noise(z, snr, rng=0) - z
        assert np.allclose(10 * np.log10(_power(z) / _power(noise)), snr, atol=0.3)


def test_fading_keeps_the_mean_power_and_varies_the_level():
    z = _tone(n_windows=64, L=100_000)
    out = au.fading(z, FS, doppler_hz=20.0, k_db=0.0, rng=0)
    assert abs(float(_power(out).mean()) - 1.0) < 0.05
    assert np.std(np.abs(out), axis=-1).mean() > 0.1


def test_quantise_uses_the_requested_resolution():
    z = au.add_noise(_tone(), 20.0, rng=0)
    for bits in (4, 8):
        levels = len(np.unique(np.round(au.quantise(z[0], bits=bits).real, 6)))
        assert 2 ** (bits - 2) < levels <= 2 ** bits


def test_spur_appears_at_its_frequency():
    z = au.add_noise(_tone(), 40.0, rng=0)
    S = np.abs(np.fft.fft(au.add_spur(z, FS, 30_000.0, level_db=-20.0, rng=0)[0])) ** 2
    f = np.fft.fftfreq(z.shape[-1], 1 / FS)
    ratio = S[np.abs(f - 30_000.0).argmin()] / S[np.abs(f - 1000.0).argmin()]
    assert abs(10 * np.log10(ratio) + 20.0) < 1.0


def test_seed_makes_the_result_repeatable():
    z = _tone()
    a, b = au.random_conditions(z, FS, rng=7), au.random_conditions(z, FS, rng=7)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, au.random_conditions(z, FS, rng=8))


def test_random_crop():
    out = au.random_crop(_tone(), 1024, rng=0)
    assert out.shape == (4, 1024)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
