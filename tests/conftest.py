"""Shared synthetic inputs. No test here needs the challenge data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plathfp.synth import FS, WINDOW, Radio, fm_signal

F_446 = 446_068_750
F_149 = 149_100_000


def segment(radio: Radio, carrier_hz: float, seed: int, snr_db: float = 40.0) -> np.ndarray:
    """One 5 s segment as (10, WINDOW) complex windows."""
    return fm_signal(radio, 5.0, carrier_hz, snr_db=snr_db, rng=seed).reshape(10, WINDOW)


@pytest.fixture(scope="session")
def fs() -> np.float64:
    return np.float64(FS)


@pytest.fixture(scope="session")
def seg_tone114() -> np.ndarray:
    """Carrier at -900 Hz drifting -6 Hz/s, 114.8 Hz tone, wander 0.30 Hz rms per band."""
    return segment(Radio("a", ctcss=(114.8, 357.0), wander_hz=0.30, drift_hz_s=-6.0), -900.0, 0)


@pytest.fixture(scope="session")
def seg_tone123() -> np.ndarray:
    return segment(Radio("b", ctcss=(123.0, 1420.0)), 120.0, 1)


@pytest.fixture(scope="session")
def seg_line() -> np.ndarray:
    """Carrier at +120 Hz with a 3976 Hz FM line of 5 Hz deviation and 2 Hz at 7952 Hz."""
    return segment(Radio("c", line=(3976.0, 5.0, 2.0)), 120.0, 2)


@pytest.fixture(scope="session")
def seg_plain() -> np.ndarray:
    return segment(Radio("d"), 120.0, 3)


@pytest.fixture(scope="session")
def noise_window() -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.standard_normal(WINDOW) + 1j * rng.standard_normal(WINDOW)).astype(np.complex64)


# ----------------------------------------------------------------------------- hand-built segment tables
# Offsets of the five radios relative to D02 in ppm, as the library learns them.
PPM = {"D01": -2.5, "D02": 0.0, "D03": 0.72, "D04": -2.9, "D05": -0.69}
MARKER = {"D01": "tone114", "D02": "spur", "D03": "plain", "D04": "tone114", "D05": "tone123"}
RX_OFFSET_HZ = {"hackrf": 310.0, "pluto": -140.0}


def segment_row(receiver: str, freq: int, ppm: float, mk: str, **extra) -> dict:
    """One row of a segment table with neutral values for everything not given."""
    lo = RX_OFFSET_HZ[receiver] * freq / F_446
    row = {"receiver": receiver, "freq": float(freq), "domain": f"{receiver}_{freq}", "at446": freq == F_446,
           "cfo_hz": lo + ppm * freq / 1e6, "mk": mk, "slope": 0.0, "lresid": 0.0, "hp_f50": 300.0,
           "b4k": -30.0, "b9k": -25.0, "b17k": -20.0, "h4k": -30.0, "h9k": -25.0, "h17k": -20.0, "h30k": -15.0,
           "sp3976": 0.0, "am68k": 0.0, "line_dev_hz": 0.2, "line_excess_db": 8.0, "pair_s": 0.0,
           "onset": False, "wander_g": np.nan, "w_chain": np.nan}
    row.update(extra)
    return row


@pytest.fixture(scope="session")
def labelled_table() -> pd.DataFrame:
    """Training table: five radios, two receivers, three runs, three segments each."""
    rng = np.random.default_rng(7)
    rows = []
    for dev, ppm in PPM.items():
        for rx in ("hackrf", "pluto"):
            for run in (1, 2, 3):
                for _ in range(3):
                    drifting = dev in ("D01", "D04")
                    rows.append(segment_row(
                        rx, F_446, ppm + rng.normal(0, 0.01), MARKER[dev], label=dev, run=run,
                        slope=(-12.0 if dev == "D04" else -6.0 if dev == "D01" else 0.0) + rng.normal(0, 0.5),
                        lresid=(0.4 if dev == "D01" else 0.0) + rng.normal(0, 0.02),
                        h4k=-30.0 + (1.5 if dev == "D04" else 0.0) + rng.normal(0, 0.1),
                        b4k=-30.0 + (1.5 if dev == "D04" else 0.0) + rng.normal(0, 0.1),
                        wander_g=0.3 if dev == "D01" else 0.12 if drifting else np.nan))
    return pd.DataFrame(rows, index=[f"train{i:03d}" for i in range(len(rows))])


def segment_table(rows: list) -> pd.DataFrame:
    """Test segment table from ``segment_row`` dicts; the marker class goes to mk5 as well."""
    T = pd.DataFrame(rows, index=[f"seg{i:03d}" for i in range(len(rows))])
    T["mk5"] = T.mk
    return T
