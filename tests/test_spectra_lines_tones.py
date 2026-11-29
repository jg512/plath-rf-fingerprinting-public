"""Band bank, the envelope gate, the 3976 Hz line and the CTCSS reading on synthetic segments."""
import numpy as np
import pandas as pd

from plathfp import lines, spectra, tones
from plathfp.demod import GATE
from plathfp.synth import FS


def test_bank_has_193_values_and_a_small_cv_for_a_carrier(seg_plain, fs):
    b = spectra.window_bank(seg_plain[0], fs)
    assert b.shape == (193,) and len(spectra.BANK_COLUMNS) == 193
    assert b[-1] < 0.05


def test_envelope_gate_rejects_noise(noise_window, seg_plain, fs):
    assert spectra.window_bank(noise_window, fs)[-1] > GATE      # complex noise: CV about 0.52
    assert spectra.window_spectra(noise_window, fs) is None
    S, FM, AM = spectra.window_spectra(seg_plain[0], fs)
    assert S.shape == (16384,) and FM.shape == (8193,) and AM.shape == (8193,)


def test_segment_spectra_is_the_median_of_the_signal_windows(seg_plain, noise_window, fs):
    per_window = [spectra.window_spectra(w, fs) for w in (seg_plain[0], seg_plain[1], noise_window)]
    S, FM, AM = spectra.segment_spectra(per_window)
    assert S.shape == (16384,) and abs(int(np.argmax(S)) - 8192) <= 1       # carrier moved to the centre
    assert spectra.segment_spectra([None, None]) is None


def test_line_is_read_in_hz_of_deviation(seg_line):
    r = lines.line_segment(seg_line, FS, "seg")
    assert abs(r["line_dev_hz"] - 5.0) < 0.2
    assert abs(r["line_f_hz"] - 3976.0) < 0.3
    assert r["line_excess_db"] > 30
    assert abs(r["h2_dev_hz"] - 2.0) < 0.2 and abs(r["h2_f_hz"] - 7952.0) < 0.3
    assert abs(r["cfo_hz"] - 120.0) < 1.0
    assert r["n_win"] == 10


def test_no_line_reads_below_one_hz(seg_plain):
    r = lines.line_segment(seg_plain, FS, "seg")
    assert r["line_dev_hz"] < 1.0 and r["line_excess_db"] < 15


def test_line_segment_needs_six_windows(seg_line):
    assert lines.line_segment(seg_line[:5], FS, "seg") is None


def test_harmonic_pair(seg_line, seg_plain):
    f, s = lines.best_pair(lines.coherent_peaks(list(seg_line), FS))
    assert abs(f - 3976.0) < 0.3 and s > 15
    f, s = lines.best_pair(lines.coherent_peaks(list(seg_plain), FS))
    assert np.isnan(f) and s == 0.0


def test_pair_needs_the_harmonic_at_exactly_twice_the_frequency():
    assert lines.best_pair([(3976.0, 30.0), (7952.2, 20.0)]) == (3976.0, 20.0)
    assert lines.best_pair([(3976.0, 30.0), (7953.0, 20.0)])[1] == 0.0      # 1 Hz off: no pair
    assert lines.best_pair([(3940.0, 30.0), (7880.0, 20.0)])[1] == 0.0      # outside the window


def test_line_markers_gate(seg_line, seg_plain):
    X = pd.DataFrame([lines.line_segment(seg_line, FS, "a"), lines.line_segment(seg_plain, FS, "b")]).set_index("key")
    X["receiver"] = "pluto"
    m = lines.line_markers(X)
    assert m.line.tolist() == [True, False]


def test_line_markers_thresholds():
    X = pd.DataFrame({"line_dev_hz": [4.0, 0.5, 4.0, 4.0, 60.0, 4.0],
                      "line_excess_db": [20.0, 20.0, 13.0, 13.0, 30.0, 6.0],
                      "receiver": ["pluto", "pluto", "pluto", "hackrf", "pluto", "pluto"]})
    pair = pd.Series([0.0, 0.0, 12.5, 9.0, 0.0, 20.0])
    m = lines.line_markers(X, pair)
    # strong line; sub-Hz trace; saved by the pair; pair too weak for the HackRF threshold of 10;
    # deviation above 40 Hz; local noise above 1 Hz per bin
    assert m.line.tolist() == [True, False, True, False, False, False]
    assert m.weak.tolist() == [False, True, False, False, False, False]


def test_welch_peak_measures_a_line_over_its_background():
    P = np.zeros((2, 8193))
    P[0, 326] = 20.0                                   # 3976 Hz is bin 326 at 12.2 Hz per bin
    lvl = lines.welch_peak(P, lines.WELCH_HZ, 3976)
    assert lvl.tolist() == [20.0, 0.0]


def test_tone_census_reads_frequency_and_deviation(seg_tone114, seg_tone123, fs):
    f, dev = tones.tone_census(seg_tone114[2:6].ravel(), fs)
    assert abs(f - 114.8) < 0.05 and abs(dev - 357.0) < 5
    f, dev = tones.tone_census(seg_tone123[2:6].ravel(), fs)
    assert abs(f - 123.0) < 0.05 and abs(dev - 1420.0) < 10


def test_wander_is_measured_only_with_the_114_hz_tone(seg_tone114, seg_tone123, seg_plain, fs):
    w = tones.wander_segment(seg_tone114, fs, False)
    assert abs(w["wander_g"] - 0.30) < 0.01 and w["tone_f"] == 114.8
    assert tones.wander_segment(seg_tone123, fs, False) is None
    assert tones.wander_segment(seg_plain, fs, False) is None
