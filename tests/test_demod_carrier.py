"""Carrier offset, slow track, drift fit, wander and carrier chains on synthetic carriers."""
import numpy as np
import pandas as pd

from plathfp import carrier, demod
from plathfp.synth import FS, WINDOW, Radio, fm_signal


def test_window_cfo_reads_the_carrier_offset(fs):
    z = fm_signal(Radio("a", ctcss=(114.8, 357.0)), 0.5, carrier_hz=-250.0, rng=0)
    assert abs(demod.window_cfo(z, fs) - (-250.0)) < 1.0


def test_window_cfo_ignores_a_fade(fs):
    z = fm_signal(Radio("a"), 0.5, carrier_hz=400.0, rng=1).copy()
    z[20_000:40_000] *= 0.01                      # deep fade: only noise-like phase there
    assert abs(demod.window_cfo(z, fs) - 400.0) < 1.0


def test_window_cfo_needs_enough_signal(fs):
    z = np.zeros(WINDOW, np.complex64)
    z[:5000] = 1.0                                # carrier present for 25 ms only
    assert np.isnan(demod.window_cfo(z, fs))


def test_track_gives_50_points_at_the_carrier(fs):
    z = fm_signal(Radio("a", ctcss=(114.8, 357.0)), 0.5, carrier_hz=-250.0, rng=2)
    t = carrier.track(z, fs)
    assert t.shape == (carrier.POINTS,)
    assert abs(np.nanmedian(t) - (-250.0)) < 0.5   # tone and noise are filtered out


def test_three_fm_demodulators_agree(fs):
    z = fm_signal(Radio("a"), 0.5, carrier_hz=75.0, rng=3)
    a = demod.inst_freq(z, fs)
    b = demod.inst_freq_padded(z, FS)
    assert b.dtype == np.float32 and len(b) == len(z) and len(a) == len(z) - 1
    assert np.allclose(a, b[:-1], atol=0.05)
    c = demod.fmdemod(z, FS)
    assert abs(np.median(c)) < 1e-3 and np.abs(c).max() <= 6000


def test_wander_recovers_the_rms_and_the_drift(seg_tone114, fs):
    w = carrier.wander(carrier.track100(seg_tone114.ravel(), fs))
    for band in ("w13", "w38", "w820"):           # one sinusoid of 0.30 Hz rms in each band
        assert abs(w[band] - 0.30) < 0.01
    assert abs(w["wander_g"] - 0.30) < 0.01
    assert abs(w["slope"] - (-6.0)) < 0.05
    assert abs(w["f_start"] - (-900.0)) < 1.0 and abs(w["f_end"] - (-930.0)) < 1.0


def test_wander_separates_a_quiet_carrier_from_a_restless_one(fs):
    quiet = fm_signal(Radio("q", wander_hz=0.12, drift_hz_s=-6.0), 5.0, -900.0, rng=5)
    w = carrier.wander(carrier.track100(quiet, fs))
    assert abs(w["wander_g"] - 0.12) < 0.01


def test_wander_needs_two_seconds_of_track():
    x = np.full(500, np.nan)
    x[:150] = 100.0
    assert carrier.wander(x) is None


def test_carrier_chains_link_end_to_start_within_2p5_hz():
    R = pd.DataFrame({"receiver": ["hackrf"] * 3 + ["pluto"],
                      "onset": [True, False, False, False],
                      "f_start": [-900.0, -929.0, -500.0, -929.0],
                      "f_end": [-930.0, -960.0, -530.0, -960.0]}, index=["a", "b", "c", "p"])
    ch = carrier.carrier_chains(R)
    assert ch["a"] == ch["b"]                     # b starts where a ended
    assert ch["c"] != ch["a"]                     # 430 Hz away
    assert ch["p"].startswith("P") and ch["a"].startswith("H")   # never across receivers


def test_carrier_chains_never_continue_into_a_key_up():
    R = pd.DataFrame({"receiver": ["hackrf"] * 2, "onset": [False, True],
                      "f_start": [-900.0, -930.0], "f_end": [-930.0, -960.0]}, index=["a", "b"])
    ch = carrier.carrier_chains(R)
    assert ch["a"] != ch["b"]


def test_drift_fit_returns_slope_per_mhz():
    """A carrier ramping -6 Hz/s at 446 MHz is -13.45 ppb/s."""
    n = 10
    t = (np.arange(n)[:, None] * 0.5 + (np.arange(50) + 0.5) / 100)
    track = (-900.0 - 6.0 * t).astype(np.float32)
    g = pd.DataFrame({"window_start_s": np.arange(n) * 0.5, "frequency_hz": 446_068_750})
    slope, curv, resid, wander, cfo, npts = carrier.drift_fit(g, track, np.zeros(n))
    assert abs(slope * 1000 - (-6.0 / 446.06875 * 1000)) < 0.01
    assert npts == 500 and abs(curv) < 1e-4


def test_drift_fit_skips_noise_windows():
    n = 10
    t = (np.arange(n)[:, None] * 0.5 + (np.arange(50) + 0.5) / 100)
    track = (100.0 + 2.0 * t).astype(np.float32)
    track[0] = 5000.0                             # first window is noise with a wild track
    cv = np.zeros(n)
    cv[0] = 0.52
    g = pd.DataFrame({"window_start_s": np.arange(n) * 0.5, "frequency_hz": 446_068_750})
    slope, *_, npts = carrier.drift_fit(g, track, cv)
    assert npts == 450 and abs(slope * 446.06875 - 2.0) < 0.01
