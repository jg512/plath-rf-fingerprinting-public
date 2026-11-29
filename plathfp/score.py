"""Stage 4, score: how likely is a segment to come from a radio outside the library?

The score is built from per-segment evidence against every library device whose marker
class matches the segment (its candidates), in z units, per domain. A domain is one
receiver at one frequency and session (in training: one run on one receiver).

    z_c   carrier offset in ppm from the anchor, minus the device's slot, over the slot
          spread (run-to-run and within run), a per-receiver tolerance and the domain's
          own slot error measured on pinned devices
    z_s   drift slope (ppb/s) against the device, spread inflated by the domain shift
    z_r   log carrier wander against the device, same inflation
    z_f   rms z of the notched Pluto idle floors (4 bands), only where valid (Pluto 446)
    x     slot collision: how much closer the segment sits to the slot of a library
          device it is NOT a candidate for (z_c^2 minus the best other z^2, >= 0)
    z_l   D02 line weakness on Pluto (fixed weight, cannot be tuned on train)

Pinned devices are the ones whose marker is hardware or digitally exact and unique in
the library: D02 (3976 Hz line) and D05 (123.0 Hz tone). The anchor is the first pinned
device present (D02, else D05, else D03). The domain shift of a feature is the rms
difference between the pinned devices' medians in this domain and their library values.

The weighted sum of the squared terms for the best candidate is mapped to a probability
p(unknown) by a logistic curve in log(1 + D^2). Weights, receiver tolerances and the
curve are in data/tuned.json; they were fitted on training segments only, with runs,
devices and receivers held out in turn. Then:

  * the slots are widened by a 0.35 ppm retrace, which the training runs do not show;
  * a segment that carries the D02 line is not judged by its Pluto floors (floors track
    the signal-to-noise ratio, and the later session was noisier);
  * if one receiver assigns a device more often than the other receiver's count
    suggests, the surplus raises p (weight 0.8);
  * p gets a floor for calls that rest on a setting or on position alone.

Written score: 0.5 + 0.5 p for a segment predicted unknown, 0.5 p for one predicted
known, so every predicted unknown ranks above every predicted known.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .floors import HF

PINS = ("D02", "D05")
ANCHORS = ("D02", "D05", "D03")
ZCLIP = 36.0

RETRACE = 0.35
BETA = 0.8
P_FLOOR = {"slot": 0.25, "class link": 0.3, "chain": 0.3, "t114_hk": 0.2, "t123_off446": 0.2}
TUNED = Path(__file__).resolve().parent / "data" / "tuned.json"


def mad(x) -> float:
    """Robust standard deviation (1.4826 x median absolute deviation); NaN for fewer than 2 values."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))


class EvidenceLibrary:
    """Per device and receiver: slot offset, drift slope, wander and Pluto floors, each with a spread."""

    def fit(self, G: pd.DataFrame) -> "EvidenceLibrary":
        self.devs = sorted(G.label.unique())
        self.marker = {d: G.mk[G.label == d].mode().iloc[0] for d in self.devs}
        self.ref = next(d for d in ANCHORS + tuple(self.devs) if d in self.devs)
        self.p = {}
        for rx, g in G.groupby("receiver"):
            # offsets per run relative to the reference device of that run
            rel = pd.Series(np.nan, index=g.index)
            for r, gr in g.groupby("run"):
                ref = gr.cfo_hz[gr.label == self.ref]
                if len(ref):
                    rel[gr.index] = (gr.cfo_hz - ref.median()) / gr.freq * 1e6
            for d in self.devs:
                m = (g.label == d).to_numpy()
                gd = g[m]
                if not len(gd):
                    continue
                rd = rel[m]
                per_run = rd.groupby(gd.run).median()
                sd_run = per_run.std() if len(per_run) > 1 else 0.05
                e = {"off": float(np.nanmedian(rd)),
                     "off_sd": float(max(np.sqrt(np.nan_to_num(sd_run) ** 2 + np.nan_to_num(mad(rd)) ** 2), 0.02))}
                warm = gd[gd.run > 1] if (gd.run > 1).sum() >= 3 else gd
                e["slope"], e["slope_sd"] = float(warm.slope.median()), float(max(np.nan_to_num(mad(warm.slope), nan=3.0), 1.0))
                e["res"], e["res_sd"] = float(gd.lresid.median()), float(max(np.nan_to_num(mad(gd.lresid), nan=0.1), 0.08))
                if rx == "pluto":
                    F = gd[HF]
                    e["fl"] = F.median().to_numpy()
                    e["fl_sd"] = np.maximum(np.nan_to_num(F.apply(mad).to_numpy(), nan=0.3), 0.3)
                self.p[(d, rx)] = e
        return self


def evidence(X: pd.DataFrame, lib: EvidenceLibrary, floors_valid: bool, line_col: str | None = None,
             src_rx: str | None = None, extra_var: float = 0.0, hidden: tuple = ()) -> pd.DataFrame:
    """Evidence rows (segment x candidate) for the segments of ONE domain.

    Columns: seg, cand ("" for a marker conflict), z_c2_raw parts (num, base_var, dev2),
    z_s2, z_r2, z_f2, x parts, z_l2. The cfo z is kept as numerator and variance parts so
    that the receiver tolerance can be varied without recomputing. ``src_rx`` names the
    receiver whose library entries are used (receiver hold-out: the other one).
    ``extra_var`` (ppm^2) widens every slot, used on the test for the retrace after
    power cycling, which the training runs do not show. ``hidden`` lists devices whose
    hardware marker cannot be observed in this domain (D02's line on HackRF at 446 MHz);
    they are candidates for a toneless segment as well.
    """
    rx = src_rx or X.receiver.iloc[0]       # library receiver (differs in the receiver hold-out)
    trx = X.receiver.iloc[0]
    mk = X.mk.to_numpy()
    cfo, freq = X.cfo_hz.to_numpy(float), X.freq.to_numpy(float)
    devs = [d for d in lib.devs if (d, rx) in lib.p]
    # pinned devices present in this domain (unique marker within the library)
    def unique_marker(d):
        return sum(lib.marker[e] == lib.marker[d] for e in devs) == 1
    pins = {d: (mk == lib.marker[d]) for d in devs if d in ANCHORS and unique_marker(d) and (mk == lib.marker[d]).any()}
    anc_dev = next((d for d in ANCHORS if d in pins), None)
    if anc_dev is None:
        rel = np.full(len(X), np.nan)
        dev_c2 = 0.0
    else:
        anc = np.median(cfo[pins[anc_dev]]) - lib.p[(anc_dev, rx)]["off"] * freq[0] / 1e6
        rel = (cfo - anc) / freq * 1e6
        others = [d for d in PINS if d in pins and d != anc_dev]
        dev_c2 = float(np.mean([(np.median(rel[pins[d]]) - lib.p[(d, rx)]["off"]) ** 2 for d in others])) if others else 0.0
        # plus the spread of the anchor's own segments (receiver LO wander inside the domain)
        dev_c2 += float(np.nan_to_num(mad(rel[pins[anc_dev]]))) ** 2
    # domain shift of slope and wander from the pinned devices
    def dev2(col, key):
        v = [(np.nanmedian(X[col].to_numpy()[pins[d]]) - lib.p[(d, rx)][key]) ** 2 for d in PINS if d in pins]
        return float(np.mean(v)) if v else 0.0
    ds2, dr2 = dev2("slope", "slope"), dev2("lresid", "res")
    rows = []
    slope, lres = X.slope.to_numpy(float), X.lresid.to_numpy(float)
    F = X[HF].to_numpy(float)
    line = X[line_col].to_numpy(float) if line_col else np.full(len(X), np.nan)
    # cfo distance of every segment to every library slot (for the collision term)
    slot_num = {d: (rel - lib.p[(d, rx)]["off"]) ** 2 for d in devs}
    slot_var = {d: lib.p[(d, rx)]["off_sd"] ** 2 for d in devs}
    for i, seg in enumerate(X.index):
        cands = [d for d in devs if lib.marker[d] == mk[i] or (mk[i] == "plain" and d in hidden)]
        if not cands:
            rows.append({"seg": seg, "cand": "", "conflict": 1})
            continue
        for c in cands:
            e = lib.p[(c, rx)]
            r = {"seg": seg, "cand": c, "conflict": 0, "c_num": slot_num[c][i] if np.isfinite(rel[i]) else np.nan,
                 "c_var": slot_var[c] + extra_var, "c_dev2": dev_c2}
            r["z_s2"] = min((slope[i] - e["slope"]) ** 2 / (e["slope_sd"] ** 2 + ds2), ZCLIP) if np.isfinite(slope[i]) else 0.0
            r["z_r2"] = min((lres[i] - e["res"]) ** 2 / (e["res_sd"] ** 2 + dr2), ZCLIP) if np.isfinite(lres[i]) else 0.0
            if floors_valid and trx == "pluto" and "fl" in e and np.isfinite(F[i]).all():
                r["z_f2"] = min(float(np.mean(((F[i] - e["fl"]) / e["fl_sd"]) ** 2)), ZCLIP)
            else:
                r["z_f2"] = 0.0
            # collision: nearest non-candidate slot (numerator and variance kept apart)
            nc = [d for d in devs if d not in cands]
            if nc and np.isfinite(rel[i]):
                j = min(nc, key=lambda d: slot_num[d][i] / slot_var[d])
                r["n_num"], r["n_var"] = slot_num[j][i], slot_var[j] + extra_var
            else:
                r["n_num"], r["n_var"] = np.nan, np.nan
            r["z_l2"] = (max(0.0, (12.0 - line[i]) / 3.0) ** 2) if (c == "D02" and trx == "pluto" and np.isfinite(line[i])) else 0.0
            rows.append(r)
    return pd.DataFrame(rows)


def combine(E: pd.DataFrame, w: dict, tol: dict, rx: np.ndarray | pd.Series) -> pd.Series:
    """D^2 per evidence row for weights ``w`` and per-receiver cfo tolerance ``tol``."""
    t2 = np.array([tol[r] for r in rx]) ** 2
    kd = w.get("k_dev", 1.0)
    var_c = E.c_var.to_numpy() + t2 + kd * E.c_dev2.to_numpy()
    zc2 = np.minimum(np.nan_to_num(E.c_num.to_numpy() / var_c, nan=0.0), ZCLIP)
    zn2 = np.nan_to_num(E.n_num.to_numpy() / (E.n_var.to_numpy() + t2 + kd * E.c_dev2.to_numpy()), nan=ZCLIP)
    x = np.clip(zc2 - np.minimum(zn2, ZCLIP), 0, ZCLIP)
    d2 = (w["c"] * zc2 + w["s"] * E.z_s2.to_numpy() + w["r"] * E.z_r2.to_numpy() + w["f"] * E.z_f2.to_numpy()
          + w["x"] * x + w.get("l", 1.0) * E.z_l2.to_numpy())
    d2 = np.where(E.conflict.to_numpy() == 1, w.get("M", 200.0), d2)
    return pd.Series(d2, index=E.index)


def count_excess(T: pd.DataFrame) -> pd.Series:
    """Share of a receiver's calls for a device that the other receiver's count does not back.

    Both receivers record the same emissions, so per frequency they should assign each
    device about equally often (scaled by how many segments each receiver has). The
    surplus share, 0 to 1, goes to every segment of the over-represented group.
    """
    e = pd.Series(0.0, index=T.index)
    for f, g in T.groupby("freq"):
        N = g.receiver.value_counts()
        for d, gd in g[g.pred != "unknown"].groupby("pred"):
            n = gd.receiver.value_counts()
            for rx in n.index:
                other = "pluto" if rx == "hackrf" else "hackrf"
                exp = n.get(other, 0) * N[rx] / N[other]
                e[gd.index[gd.receiver == rx]] = max(0.0, n[rx] - exp) / n[rx]
    return e


def calib_markers(T: pd.DataFrame) -> pd.Series:
    """Final marker classes reduced to the ones the evidence library knows."""
    mk = T.mk_final.replace({"spur_chain": "spur", "weakline": "plain", "comb70": "plain"})
    return mk


def scores(G, T, cfg):
    """Evidence distance to the best candidate (d2), p(unknown) and that candidate, per test segment."""
    lib = EvidenceLibrary().fit(G)
    X = T.copy()
    X["mk"] = calib_markers(T)
    X["line"] = X.line_excess_db
    Es = []
    for dom, g in X.groupby("domain"):
        E = evidence(g, lib, floors_valid=("pluto" in dom and "446" in dom), line_col="line", extra_var=RETRACE ** 2)
        E["rx"], E["domain"] = g.receiver.iloc[0], dom
        Es.append(E)
    E = pd.concat(Es, ignore_index=True)
    # a line-confirmed D02 segment is not judged by its Pluto floors (floors track SNR;
    # the test D02 at 446 is 5 dB noisier than in train)
    lined = set(T.index[T.mk_final == "spur"])
    E.loc[(E.cand == "D02") & E.seg.isin(lined), "z_f2"] = 0.0
    E["d2"] = combine(E, cfg["w"], cfg["tol"], E.rx.to_numpy()).to_numpy()
    best = E.sort_values("d2").groupby("seg").first()
    d2 = best.d2.reindex(T.index)
    p = 1 / (1 + np.exp(-(cfg["platt"]["a"] * np.log1p(d2) + cfg["platt"]["b"])))
    return pd.DataFrame({"d2": d2, "p": p, "cand": best.cand.reindex(T.index)})


def score(G: pd.DataFrame, T: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Calibrated unknown_score per test segment.

    Args:
        G: labelled segment table (segments_trainval.pkl).
        T: decided test table from ``rules.decide``.
        cfg: score model weights; default data/tuned.json.

    Returns:
        T with d2, p_ev, p, cand, excess and unknown_score.
    """
    cfg = cfg or json.loads(TUNED.read_text())
    S = scores(G, T, cfg)
    T = T.join(S)
    T["excess"] = count_excess(T)
    T["p_ev"] = T.p
    p = 1 - (1 - T.p) * (1 - BETA * T.excess)
    # floors for calls that rest on a setting or on position alone
    fl = np.zeros(len(T))
    fl = np.where(T.d03_by == "slot", P_FLOOR["slot"], fl)
    fl = np.where(T.d03_by == "class link", P_FLOOR["class link"], fl)
    fl = np.where(T.mk_final == "spur_chain", P_FLOOR["chain"], fl)
    fl = np.where((T.mk_final == "tone114") & (T.receiver == "hackrf") & (T.pred != "unknown"), P_FLOOR["t114_hk"], fl)
    fl = np.where((T.mk_final == "tone123") & ~((T.receiver == "pluto") & T.at446) & (T.pred != "unknown"), P_FLOOR["t123_off446"], fl)
    p = np.maximum(p, fl)
    # a HackRF D01/D04 call with a small wander likelihood ratio (|LLR| < 2) is a low
    # confidence choice between the two: p at least 0.8
    if "llr" in T:
        lowm = (T.mk_final == "tone114") & (T.receiver == "hackrf") & (T.pred != "unknown") & (T.llr.abs() < 2)
        p = np.where(lowm, np.maximum(p, 0.8), p)
    T["p"] = np.clip(p, 1e-4, 1 - 1e-3)
    unk = (T.pred == "unknown").to_numpy()
    tb = 1e-4 * np.tanh(np.nan_to_num(T.d2.to_numpy()) / 400)
    T["unknown_score"] = np.where(unk, 0.5 + 0.5 * T.p, 0.5 * T.p) + tb
    return T
