"""Synthetic FM handhelds, for tests and examples that must run without the challenge data.

Nothing here comes from the recordings. The signals are plain narrow-band FM carriers
with the traits the pipeline measures put in by hand: a carrier offset in ppm, a drift
while keyed, slow carrier wander, an optional CTCSS tone, an optional narrow FM line
with its harmonic and an optional sub-audio comb. Two "receivers" see every emission
with their own LO offset and noise level.

    from plathfp.synth import Radio, fm_signal, make_release
    z = fm_signal(Radio("demo", ctcss=(114.8, 357.0)), seconds=5.0, carrier_hz=-250.0)
    make_release("synthetic_release")          # train/ val/ test/ like the real release
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

FS = 200_000.0
WINDOW = 100_000                 # samples per 0.5 s window
F_446 = 446_068_750
F_149 = 149_100_000
RX_LO_HZ = {"hackrf": 310.0, "pluto": -140.0}       # receiver LO error at 446 MHz
RX_SNR_DB = {"hackrf": 32.0, "pluto": 46.0}
# The simulated HackRF has a weak fixed spur of its own. At 446 MHz it lands 68.58 kHz
# below the carrier of the radio "D02" and nowhere special for the others, so in the
# training session it looks like a D02 trait although the receiver makes it. The real
# recordings contain a line of this kind; the pipeline must not rely on it on new data.
HACKRF_SPUR_HZ = -(68580.0 - RX_LO_HZ["hackrf"])
HACKRF_SPUR_DBC = -50.0


@dataclass
class Radio:
    """One simulated transmitter.

    Args:
        name: label written to meta.csv ("unknown" radios get no label in the test split).
        ppm: carrier offset of its crystal in parts per million.
        drift_hz_s: carrier drift while keyed, in Hz per second.
        wander_hz: rms of each of three slow FM components (2, 5 and 12 Hz).
        ctcss: (tone frequency in Hz, deviation in Hz) or None.
        line: (frequency in Hz, deviation in Hz, deviation of the harmonic at 2f) or None.
        line_seconds: the line is switched off this long after key-up.
        comb_hz: fundamental of a sub-audio comb with two harmonics, or None.
    """

    name: str
    ppm: float = 0.0
    drift_hz_s: float = 0.0
    wander_hz: float = 0.03
    ctcss: tuple | None = None
    line: tuple | None = None
    line_seconds: float = 1e9
    comb_hz: float | None = None


def known_radios() -> list[Radio]:
    """Five radios with the same kinds of traits as the five in the challenge."""
    return [
        Radio("D01", ppm=-2.5, drift_hz_s=-3.0, wander_hz=0.30, ctcss=(114.8, 357.0)),
        Radio("D02", ppm=0.0, line=(3976.0, 4.0, 2.0)),
        Radio("D03", ppm=0.72),
        Radio("D04", ppm=-2.9, drift_hz_s=-6.0, wander_hz=0.12, ctcss=(114.8, 357.0)),
        Radio("D05", ppm=-0.69, ctcss=(123.0, 1420.0)),
    ]


def fm_signal(radio: Radio, seconds: float, carrier_hz: float = 0.0, fs: float = FS, snr_db: float = 40.0,
              speech_dev_hz: float = 0.0, lead_in_s: float = 0.0, rng=None) -> np.ndarray:
    """Complex baseband of one keyed transmission.

    Args:
        radio: the transmitter.
        seconds: length of the keyed part.
        carrier_hz: carrier offset at key-up as the receiver sees it.
        fs: sample rate.
        snr_db: carrier power over the noise power in the full band.
        speech_dev_hz: rms deviation of band-limited noise standing in for speech,
            switched on and off every second so that some windows stay quiet.
        lead_in_s: noise-only time before the carrier appears (a key-up).
        rng: numpy Generator or seed.

    Returns:
        complex64 samples, lead-in included.
    """
    rng = np.random.default_rng(rng)
    n = int(round(seconds * fs))
    t = np.arange(n) / fs
    f = carrier_hz + radio.drift_hz_s * t
    for hz in (2.0, 5.0, 12.0):
        f = f + radio.wander_hz * np.sqrt(2) * np.cos(2 * np.pi * hz * t + rng.uniform(0, 2 * np.pi))
    if radio.ctcss:
        f = f + radio.ctcss[1] * np.cos(2 * np.pi * radio.ctcss[0] * t)
    if radio.line:
        on = t < radio.line_seconds
        f = f + on * (radio.line[1] * np.cos(2 * np.pi * radio.line[0] * t)
                      + radio.line[2] * np.cos(2 * np.pi * 2 * radio.line[0] * t))
    if radio.comb_hz:
        for k in (1, 2, 3):
            f = f + 40.0 / k * np.cos(2 * np.pi * k * radio.comb_hz * t)
    if speech_dev_hz > 0:
        sos = signal.butter(6, [300, 2800], "bandpass", fs=fs, output="sos")
        s = signal.sosfiltfilt(sos, rng.standard_normal(n))       # steep: nothing left near 4 kHz
        s *= speech_dev_hz / (s.std() + 1e-12)
        f = f + s * ((t % 2.0) < 1.0)
    z = np.exp(2j * np.pi * np.cumsum(f) / fs)
    lead = int(round(lead_in_s * fs))
    z = np.r_[np.zeros(lead, complex), z]
    sigma = np.sqrt(10 ** (-snr_db / 10) / 2)
    z = z + sigma * (rng.standard_normal(len(z)) + 1j * rng.standard_normal(len(z)))
    return z.astype(np.complex64)


def to_int16(z: np.ndarray) -> np.ndarray:
    """Complex samples to the release layout (..., 2) int16, scaled to the peak component."""
    peak = max(np.abs(z.real).max(), np.abs(z.imag).max())
    x = np.stack([z.real, z.imag], -1) / peak * 32767.0
    return np.round(x).astype(np.int16)


def _emission(radio: Radio, rx: str, freq_hz: int, segments: int, onset: bool, lo_ppm: float, rng,
              lo_ppm_per_s: float = 0.0) -> np.ndarray:
    """Windows (n, WINDOW, 2) int16 of one emission as one receiver records it.

    ``lo_ppm`` is the receiver LO error at the start of the emission on top of its fixed
    offset, ``lo_ppm_per_s`` how fast that error moves while recording.
    """
    carrier = (radio.ppm + lo_ppm) * freq_hz / 1e6 + RX_LO_HZ[rx] * freq_hz / F_446
    radio = Radio(**{**radio.__dict__, "drift_hz_s": radio.drift_hz_s + lo_ppm_per_s * freq_hz / 1e6})
    lead = 0.15 if onset else 0.0
    seconds = segments * 5.0 - lead
    z = fm_signal(radio, seconds, carrier, snr_db=RX_SNR_DB[rx], speech_dev_hz=900.0, lead_in_s=lead, rng=rng)
    if rx == "hackrf":
        t = np.arange(len(z)) / FS
        z = z + (10 ** (HACKRF_SPUR_DBC / 20) * np.exp(2j * np.pi * HACKRF_SPUR_HZ * t)).astype(np.complex64)
    return to_int16(z[:segments * 10 * WINDOW]).reshape(segments * 10, WINDOW, 2)


def _write_split(root: Path, split: str, rows: list, blocks: list) -> None:
    out = root / split
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.DataFrame(rows)
    meta.insert(0, "idx", np.arange(len(meta)))
    meta.insert(0, "example_id", [f"{split}{i:06d}" for i in range(len(meta))])
    np.save(out / "X.npy", np.concatenate(blocks))
    meta.to_csv(out / "meta.csv", index=False)


def make_release(root: str | Path, seed: int = 0, train_runs: int = 3, segments: int = 2,
                 test_segments: int = 3, with_unstable_lo: bool = False) -> Path:
    """Write a small release-like folder: train/, val/ and test/ with X.npy and meta.csv.

    Train and val hold the five known radios at 446 MHz on both receivers (val is one
    more run). The test split holds a later 446 MHz session and a 149 MHz session; each
    has the known radios and radios the library has never seen, cut into 5 s segments
    with unrelated ids.

    Args:
        root: folder to create.
        seed: seed of every random draw.
        train_runs: number of training runs (val is run ``train_runs + 1``).
        segments: 5 s segments per labelled transmission.
        test_segments: 5 s segments per test transmission.
        with_unstable_lo: let the Pluto LO move by 0.012 ppm per second during the
            149 MHz session and give the 123 Hz radio enough segments there for the
            pipeline to notice.

    Returns:
        The release folder.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    radios = known_radios()
    for split, runs in (("train", range(1, train_runs + 1)), ("val", [train_runs + 1])):
        rows, blocks = [], []
        for run in runs:
            for radio in radios:
                # a small run-to-run retrace, and a colder (faster drifting) first run
                emitted = Radio(**{**radio.__dict__, "ppm": radio.ppm + rng.normal(0, 0.01),
                                   "drift_hz_s": radio.drift_hz_s * (1.5 if run == 1 else 1.0)})
                for rx in ("hackrf", "pluto"):
                    X = _emission(emitted, rx, F_446, segments, True, rng.normal(0, 0.01), rng)
                    tid = f"{radio.name}_S1_{rx}_run{run}_000"
                    for w in range(len(X)):
                        rows.append({"transmission_id": tid, "window_index": w, "window_start_s": 0.5 * w,
                                     "contains_onset": w == 0, "receiver": rx, "frequency_hz": F_446, "fs": FS,
                                     "label": radio.name, "run": run, "snr_db": RX_SNR_DB[rx]})
                    blocks.append(X)
        _write_split(root, split, rows, blocks)

    d02, d03, d05 = radios[1], radios[2], radios[4]
    sessions = {
        F_446: [Radio(**{**d02.__dict__, "line_seconds": 5.0 * (test_segments - 1)}), d03, d05, radios[0], radios[3],
                Radio("unknown", ppm=2.3),
                Radio("unknown", ppm=1.4, ctcss=(114.8, 357.0), wander_hz=0.2),
                Radio("unknown", ppm=-3.4, ctcss=(123.0, 1420.0))],
        F_149: [Radio(**{**d02.__dict__, "line": (3970.0, 4.0, 2.0)}),
                Radio("D03", ppm=1.03, comb_hz=70.0), Radio("D05", ppm=-1.17, ctcss=(123.0, 1420.0)),
                Radio("unknown", ppm=0.06)],
    }
    rows, blocks = [], []
    for freq, emitters in sessions.items():
        clock = 0.0
        for radio in emitters:
            nseg = test_segments
            if with_unstable_lo and freq == F_149 and radio.name == "D05":
                nseg = 10
            common_seed = int(rng.integers(1 << 31))
            for rx in ("hackrf", "pluto"):
                lo, lo_rate = 0.0, 0.0
                if with_unstable_lo and freq == F_149 and rx == "pluto":
                    lo_rate = 0.012                      # ppm per second
                    lo = lo_rate * clock
                X = _emission(radio, rx, freq, nseg, True, lo, np.random.default_rng(common_seed + (rx == "pluto")),
                              lo_rate)
                for s in range(nseg):
                    tid = f"{rng.integers(16 ** 10):010x}"
                    for w in range(10):
                        rows.append({"transmission_id": tid, "window_index": w, "window_start_s": 0.5 * w,
                                     "contains_onset": s == 0 and w == 0, "receiver": rx, "frequency_hz": freq,
                                     "fs": FS})
                    blocks.append(X[10 * s:10 * s + 10])
            clock += 5.0 * nseg
    order = rng.permutation(len(blocks))          # test segments come in no particular order
    rows = [r for k in order for r in rows[10 * k:10 * k + 10]]
    _write_split(root, "test", rows, [blocks[k] for k in order])
    return root
