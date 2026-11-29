"""Stage 4, decisions: one call per test segment, a base unknown score and flags.

The test set is handled per domain, a domain being one receiver at one frequency.
Order of the evidence: 123 Hz tone > 114.8 Hz tone > D02 line > D03 slot > unknown.
A known label always needs positive evidence; everything else stays unknown.

  1. D02 is the segment with its line (``lines.line_markers``). The coarse line reading
     is accepted on the Pluto at 446 MHz only; the HackRF 68.58 kHz line is not used.
  2. Tail adoption with a duty-cycle cap: D02 switches its line off after about 20 s, so
     a toneless segment without a key-up within 0.034 ppm of a group of line segments
     is taken as a D02 tail, as long as the group has no more than
     ceil(0.5 x line segments) such candidates.
  3. The D02 segments anchor the domain: their median carrier offset is subtracted from
     every other segment of the same receiver, which cancels the receiver's own error.
     The other radios are then placed in ppm: D03 at +0.72, D05 at -0.69 (from the
     training runs), each within +-0.6 ppm to allow for a new day or band. Without any
     line in a domain the 123 Hz radio serves as anchor.
  4. If the offsets of the 123 Hz class or of the line class spread by 0.3 ppm or more
     inside a domain, that receiver's LO was moving and its slot is switched off. The
     comb class then takes the decision the same class got on the other receiver.
  5. One radio, one offset: only the group of toneless segments nearest to the centre
     of the D03 slot is called D03; a second group in the slot stays unknown.
  6. Segments with a tone must also sit in the slot of their radio (123 Hz: D05 slot;
     114.8 Hz: -4.5 to -0.9 ppm), otherwise another radio is using the same setting.
  7. D01 or D04 (same tone, same deviation): the short-term carrier wander of a
     continuous track, averaged over the segment's carrier chain. Above 0.19 Hz is D01.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .floors import HF, floor_dist, floor_sig
from .library import D05_OFF, Library, slots_from_train, tone114_sigs
from .markers import markers_v5

TAU_DH = 2.5         # HackRF drift RMS z gate for the chosen tone114 unit
TAU_F = 2.5          # Pluto 446 notched floor RMS z gate
LLR_MARGIN = 2.0     # wander likelihood ratio below which a HackRF D01/D04 call is low confidence

CHAIN_PPM = 15.0 / 446.06875          # 0.034 ppm, 15 Hz at 446 MHz
DUTY_CAP = 0.5                        # lineless chunks per line chunk in train (2 of 6 against 4)
RETRACE = 0.6                         # ppm, new day or band
LO_SPREAD = 0.3                       # ppm, tone123 cluster spread above which the domain LO is unstable
MIN_CHAIN = 3                         # segments; smaller toneless chains cannot claim the D03 slot
D14_SLOT = (-4.5, -0.9)               # ppm relative to D02 where D01 and D04 can sit
WANDER_THR = 0.19                     # Hz; training: D01 wander_g 0.19-0.41, D04 0.08-0.18, both receivers
FLOOR_SD_D03 = 1.0                    # dB, gross floor check for toneless D03 calls
TAU = 1.5


def unit_dist(X: pd.DataFrame, S: dict, dev: np.ndarray):
    """Distances of each segment to its chosen unit: Pluto 446 floor RMS z, drift RMS z."""
    rx, n = X.receiver.to_numpy(), len(X)
    fd, dd = np.full(n, np.nan), np.full(n, np.nan)
    F, sl, lr, a = X[HF].to_numpy(), X.slope.to_numpy(), X.lresid.to_numpy(), X.at446.to_numpy()
    for k in range(n):
        e = S.get((dev[k], rx[k]))
        if e is None:
            continue
        zs, zr = (sl[k] - e["s_mu"]) / e["s_sd"], (lr[k] - e["r_mu"]) / e["r_sd"]
        dd[k] = np.sqrt((zs ** 2 + 2 * zr ** 2) / 3)
        if rx[k] == "pluto" and a[k] and np.isfinite(F[k]).all():
            fd[k] = np.sqrt(np.mean(((F[k] - e["f_mu"]) / e["f_sd"]) ** 2))
    return fd, dd


def wander_llr(X: pd.DataFrame, S: dict) -> np.ndarray:
    """Log-likelihood ratio D04 against D01 from the log wander of the drift fit, per receiver."""
    out = np.full(len(X), np.nan)
    rx, lr = X.receiver.to_numpy(), X.lresid.to_numpy()
    for k in range(len(X)):
        a, b = S.get(("D04", rx[k])), S.get(("D01", rx[k]))
        if a is None or b is None or not np.isfinite(lr[k]):
            continue
        lp = [-0.5 * ((lr[k] - e["l_mu"]) / e["l_sd"]) ** 2 - np.log(e["l_sd"]) for e in (a, b)]
        out[k] = lp[0] - lp[1]
    return out


def tone114_decide(X: pd.DataFrame, lib: Library, S: dict, gate: bool = True, fair: bool = True,
                   margin: bool = True, llr_choice: bool = True, tau_dh: float = TAU_DH,
                   tau_f: float = TAU_F) -> pd.DataFrame:
    """Prediction and score for the segments with the 114.8 Hz tone.

    Args:
        X: those segments.
        lib: device library.
        S: signatures from ``library.tone114_sigs``.
        fair: when the library rejects a near segment, fall back to the nearest of the
            two units instead of always the same one.
        llr_choice: on the HackRF choose D01/D04 by the wander likelihood ratio alone;
            the Pluto keeps the floor decision.
        gate: the chosen unit must also accept the segment (drift and wander on the
            HackRF, notched floors on the Pluto), else it is unknown: a third radio
            with the same tone setting should not be forced onto one of the two.
        margin: raise the score where the likelihood ratio is small or disagrees.
    """
    out = lib.predict(X)
    pred = out.pred.to_numpy().astype(object).copy()
    dist = out.dist.to_numpy()
    cands = [d for d, e in lib.dev.items() if e["marker"] == "tone114"]
    if cands:
        D = np.stack([lib.distance(X, d) for d in cands], 1)
        near = np.array(cands, dtype=object)[D.argmin(1)]
        fallback = near if fair else np.full(len(X), "D04", dtype=object)
        pred = np.where(np.isin(pred, cands), pred, np.where(dist < 3, fallback, "unknown")).astype(object)
    hk = (X.receiver == "hackrf").to_numpy()
    llr = wander_llr(X, S)
    if llr_choice and {"D01", "D04"} <= set(cands):
        sw = hk & np.isin(pred, ["D01", "D04"]) & np.isfinite(llr)
        pred[sw] = np.where(llr[sw] > 0, "D04", "D01")
    score = 0.12 + 0.25 * np.tanh(dist / 3)
    sel = np.isin(pred, ["D01", "D04"])
    fd, dd = np.full(len(X), np.nan), np.full(len(X), np.nan)
    if sel.any():
        fd[sel], dd[sel] = unit_dist(X[sel], S, pred[sel])
    gated = np.zeros(len(X), bool)
    if gate:
        gated = sel & np.where(hk, np.nan_to_num(dd, nan=0) >= tau_dh, np.nan_to_num(fd, nan=0) >= tau_f)
        pred[gated] = "unknown"
        excess = np.where(hk, dd - tau_dh, fd - tau_f)
        score[gated] = 0.65 + 0.2 * np.tanh(np.nan_to_num(excess[gated], nan=0) / 2)
    if margin:
        lowm = sel & ~gated & hk & np.isfinite(llr) & (np.abs(llr) < LLR_MARGIN)
        score[lowm] = np.maximum(score[lowm], 0.45)
        # Pluto 446: floors decide, the wander likelihood ratio is a second opinion
        wd = np.where(llr > 0, "D04", "D01")
        disagree = sel & ~gated & ~hk & np.isfinite(llr) & (np.abs(llr) >= LLR_MARGIN) & (wd != pred)
        score[disagree] = np.maximum(score[disagree], 0.45)
    return pd.DataFrame({"pred": pred, "unknown_score": score, "dist": dist, "fd": fd, "dd": dd, "llr": llr},
                        index=X.index)


def chain_adopt(X: pd.DataFrame, mk: pd.Series) -> pd.Series:
    """Mark lineless D02 tails as ``spur_chain``.

    A toneless segment without a key-up within CHAIN_PPM of a group of line segments
    is adopted, if the group has at most ceil(DUTY_CAP x line segments) such candidates.
    The cap keeps another toneless radio that happens to sit at D02's offset from being
    swallowed: it would bring more lineless segments than D02's timer can explain.
    """
    out = mk.copy()
    for dom in X.domain.unique():
        d = (X.domain == dom).to_numpy()
        ppm = (X.cfo_hz / X.freq * 1e6).to_numpy()
        s = d & (mk == "spur").to_numpy()
        if not s.any():
            continue
        sp = np.sort(ppm[s])
        comp = np.r_[0, np.cumsum(np.diff(sp) > CHAIN_PPM)]
        cand = d & mk.isin(["plain"]).to_numpy()
        if "onset" in X:
            cand &= ~X.onset.fillna(False).to_numpy().astype(bool)
        idx = np.flatnonzero(cand)
        if not len(idx):
            continue
        dist = np.abs(ppm[idx][:, None] - sp[None, :])
        near = dist.argmin(1)
        close = dist.min(1) <= CHAIN_PPM
        for c in np.unique(comp):
            n_line = int((comp == c).sum())
            members = idx[close & (comp[near] == c)]
            cap = math.ceil(DUTY_CAP * n_line)
            if 0 < len(members) <= cap:
                out.iloc[members] = "spur_chain"
    return out


def wander_decision(Xt: pd.DataFrame) -> pd.Series:
    """D01 or D04 from the continuous carrier wander.

    ``wander_g`` is the geometric mean of the 1-3, 3-8 and 8-20 Hz residual rms of a
    100 Hz carrier track; above WANDER_THR the segment is D01, else D04. The value is
    pooled as the mean of log wander_g over the segments of one carrier chain (column
    w_chain) that have no key-up, because a key-up inflates the wander; segments with a
    key-up are used only when the chain has nothing else.
    """
    out = pd.Series(np.nan, index=Xt.index, dtype=object)
    w = np.log(Xt.wander_g.to_numpy(float))
    onset = Xt.onset.fillna(False).to_numpy().astype(bool) if "onset" in Xt else np.zeros(len(Xt), bool)
    ch = Xt.w_chain.fillna(pd.Series(Xt.index, index=Xt.index)).to_numpy() if "w_chain" in Xt else np.asarray(Xt.index)
    for c in pd.unique(ch):
        m = (ch == c) & np.isfinite(w)
        if not m.any():
            continue
        use = m & ~onset if (m & ~onset).any() else m
        out[Xt.index[m]] = "D01" if np.exp(w[use].mean()) > WANDER_THR else "D04"
    return out


def chains(ppm: np.ndarray, gap: float) -> np.ndarray:
    """Group values whose sorted neighbours are at most ``gap`` apart; returns a group number per value."""
    o = np.argsort(ppm)
    k = np.r_[0, np.cumsum(np.diff(ppm[o]) > gap)]
    out = np.empty(len(ppm), int)
    out[o] = k
    return out


def assign_v5(X: pd.DataFrame, lib: Library, sig: dict, S: dict, slots: dict, tau: float = 1.5) -> pd.DataFrame:
    """Decision per segment from its marker class and its place relative to the anchor.

    Only devices in the library can be named; a marker class that no library device
    owns stays unknown (this is what happens when a device is held out).

    Args:
        X: test segment table with the final marker class in column mk5.
        lib: device library.
        sig: notched floor signatures (``floors.floor_sig``).
        S: tone114 signatures.
        slots: slot centres per receiver (``library.slots_from_train``).
        tau: floor distance above which a call is withdrawn on the Pluto at 446 MHz.

    Returns:
        pred, base_score, rel_ppm (offset to the anchor), lo_ok (LO stable in the
        domain), mk_final, d03_by (how a D03 call or refusal came about), floor_dist,
        anchor (what anchored the domain) and, for tone114 segments, dd, fd and llr.
    """
    known = set(lib.dev)
    mk = X.mk5.to_numpy().astype(object).copy()
    cfo, freq, rx = X.cfo_hz.to_numpy(float), X.freq.to_numpy(float), X.receiver.to_numpy()
    at446 = X.at446.to_numpy()
    n = len(X)
    pred = np.full(n, "unknown", dtype=object)
    score = np.full(n, 0.8)
    rel = np.full(n, np.nan)
    lo_ok = np.zeros(n, bool)
    anchor_src = {}
    ppm = cfo / freq * 1e6
    for dom in X.domain.unique():
        d = (X.domain == dom).to_numpy()
        s = d & (mk == "spur")
        r = rx[d][0]
        if s.any():
            anc = np.median(ppm[s])
            anchor_src[dom] = "D02 line"
        elif (d & (mk == "tone123")).any():                       # no line in the domain: anchor on D05
            anc = np.median(ppm[d & (mk == "tone123")]) - D05_OFF[r]
            anchor_src[dom] = "D05 tone"
        else:
            anc = np.nan
            anchor_src[dom] = "none"
        rel[d] = ppm[d] - anc
        t = d & (mk == "tone123")
        # 5-95 percentile span of the pinned classes, needs >= 10 segments (one outlier
        # segment must not flag a domain; two LO states 0.5-0.8 ppm apart must)
        spread_t = (np.percentile(rel[t], 95) - np.percentile(rel[t], 5)) if t.sum() >= 10 else 0.0
        spread_s = (np.percentile(rel[s], 95) - np.percentile(rel[s], 5)) if s.sum() >= 10 else 0.0
        lo_ok[d] = np.isfinite(anc) and max(spread_t, spread_s) < LO_SPREAD
    # D02: line and chain-adopted tails
    s = mk == "spur"
    c = mk == "spur_chain"
    if "D02" in known:
        pred[s], score[s] = "D02", 0.12
        pred[c], score[c] = "D02", 0.5
    else:
        score[s | c] = 0.85
    # D05: tone, and it must sit in the D05 slot
    t = (mk == "tone123") & ("D05" in known)
    score[(mk == "tone123") & ~t] = 0.85
    pred[t] = "D05"
    score[t] = 0.08 + 0.25 * np.clip(np.abs(rel[t] - np.array([slots[r]["D05"] for r in rx[t]])) / RETRACE, 0, 1)
    lo = np.array([slots[r]["D05"] - RETRACE for r in rx])
    hi = np.array([slots[r]["D05"] + RETRACE for r in rx])
    bad = t & np.isfinite(rel) & ((rel < lo) | (rel > hi))
    fd5 = floor_dist(X, sig, np.full(n, "D05", dtype=object))
    bad |= t & (rx == "pluto") & at446 & np.isfinite(fd5) & (fd5 > 2 * tau)
    pred[bad], score[bad] = "unknown", 0.7
    # D01 / D04: library and gate first, then the wander decision, then the slot
    t = mk == "tone114"
    t114 = None
    if t.any():
        Xt = X[t].copy()
        Xt["mk"] = "tone114"
        t114 = tone114_decide(Xt, lib, S)
        pred[t], score[t] = t114.pred.to_numpy(), t114.unknown_score.to_numpy()
        if "wander_g" in X:
            wd = wander_decision(X[t])
            sel = t.copy()
            sel[t] = np.isin(pred[t], ["D01", "D04"]) & wd.notna().to_numpy()
            old = pred[sel].copy()
            pred[sel] = wd.reindex(X.index[sel]).to_numpy()
            flip = sel.copy()
            flip[sel] = old != pred[sel]
            score[flip] = np.maximum(score[flip], 0.45)        # the two wander readings disagree
        bad = t & np.isfinite(rel) & ((rel < D14_SLOT[0]) | (rel > D14_SLOT[1])) & (pred != "unknown")
        pred[bad], score[bad] = "unknown", np.maximum(score[bad], 0.7)
    # D03: toneless chains in the receiver's slot, one chain per session
    toneless = np.isin(mk, ["plain", "comb70", "weakline"])
    d03_by = np.full(n, "", dtype=object)
    for dom in X.domain.unique():
        d = (X.domain == dom).to_numpy()
        r = rx[d][0]
        centre = slots[r]["D03"]
        tl = d & toneless & np.isfinite(rel)
        if not tl.any():
            continue
        if not lo_ok[d][0] or "D03" not in known:
            score[tl] = 0.75
            continue                                                  # unstable LO or no D03 in the library: slot off
        idx = np.flatnonzero(tl)
        gap = CHAIN_PPM * (2 if "446" in dom else 1)                   # 30 Hz at 446, 12 Hz at 149
        k = chains(rel[idx], gap)
        med = pd.Series(rel[idx]).groupby(k).median()
        size = pd.Series(rel[idx]).groupby(k).size()
        inslot = med[(med > centre - RETRACE) & (med < centre + RETRACE) & (size >= MIN_CHAIN)]
        if inslot.empty:
            score[idx] = 0.7 + 0.25 * np.clip((np.abs(rel[idx] - centre) - RETRACE) / 1.0, 0, 1)
            continue
        win = (inslot - centre).abs().idxmin()
        for kk in np.unique(k):
            m = idx[k == kk]
            if kk == win:
                pred[m] = "D03"
                score[m] = 0.3 + 0.25 * np.abs(rel[m] - centre) / RETRACE
                d03_by[m] = "slot"
            elif kk in inslot.index:
                score[m] = 0.62 + 0.1 * np.abs(med[kk] - centre) / RETRACE        # in slot, but a second chain
                d03_by[m] = "slot taken"
            else:
                score[m] = 0.7 + 0.25 * np.clip((np.abs(rel[m] - centre) - RETRACE) / 1.0, 0, 1)
    # where the LO is unstable, the comb class follows the same class on the other receiver
    for dom in X.domain.unique():
        d = (X.domain == dom).to_numpy()
        if lo_ok[d][0]:
            continue
        comb = d & (mk == "comb70")
        if not comb.any():
            continue
        f = X.freq[d].iloc[0]
        other = (X.freq.to_numpy() == f) & (rx != rx[d][0]) & (mk == "comb70")
        if "D03" in known and other.any() and (pred[other] == "D03").mean() > 0.5:
            pred[comb], score[comb] = "D03", 0.5
            d03_by[comb] = "class link"
        else:
            score[comb] = 0.85
    nomk = toneless & ~np.isfinite(rel)
    score[nomk] = 0.85
    # Pluto 446: gross floor check for toneless D03 calls (sd floor 1 dB), per segment
    pl446 = (rx == "pluto") & at446
    sig_g = {k: (mu, np.maximum(sd, FLOOR_SD_D03)) for k, (mu, sd) in sig.items()}
    fd = floor_dist(X, sig_g, pred)
    bad = pl446 & (pred == "D03") & np.isfinite(fd) & (fd > tau)
    pred[bad], score[bad] = "unknown", np.maximum(score[bad], 0.6 + 0.3 * np.tanh((fd[bad] - tau) / 2))
    res = pd.DataFrame({"pred": pred, "base_score": score, "rel_ppm": rel, "lo_ok": lo_ok, "mk_final": mk,
                        "d03_by": d03_by, "floor_dist": fd, "anchor": X.domain.map(anchor_src)}, index=X.index)
    if t114 is not None:
        res = res.join(t114[["dd", "fd", "llr"]])
    return res


def load_inputs(T: pd.DataFrame, test_meta: pd.DataFrame, work: Path) -> pd.DataFrame:
    """Join the stage 2 evidence and the key-up flag to the stage 3 test table.

    Args:
        T: stage 3 test segment table (segments_test.pkl).
        test_meta: test window metadata (for contains_onset).
        work: work folder with lineseg_test.pkl, pairs_test.pkl, wander_test.pkl.

    Returns:
        A copy of T with the line, pair, onset and wander columns.
    """
    T = T.copy()
    L = pd.read_pickle(work / "lineseg_test.pkl")
    T = T.join(L[["line_dev_hz", "line_f_hz", "line_excess_db", "h2_dev_hz", "h2_excess_db", "n_win"]])
    P = pd.read_pickle(work / "pairs_test.pkl")
    T = T.join(P[["pair_f", "pair_s"]])
    T["onset"] = test_meta.groupby("transmission_id").contains_onset.any().reindex(T.index).fillna(False)
    E = pd.read_pickle(work / "wander_test.pkl")
    T = T.join(E[["wander_g", "chain"]].rename(columns={"chain": "w_chain"}))
    return T


def decide(G: pd.DataFrame, T: pd.DataFrame, test_meta: pd.DataFrame, work: Path) -> pd.DataFrame:
    """Decisions per test segment.

    Args:
        G: labelled segment table (segments_trainval.pkl), the library.
        T: stage 3 test segment table.
        test_meta: test window metadata.
        work: work folder with the stage 2 files.

    Returns:
        The test table with mk5 and the columns of ``assign_v5``.
    """
    T = load_inputs(T, test_meta, work)
    lib = Library(TAU, v2=True).fit(G)
    sig = floor_sig(G)
    S = tone114_sigs(G)
    slots = slots_from_train(G)
    print("slot centres from train (ppm rel. D02):", {k: {d: round(v, 3) for d, v in s.items()} for k, s in slots.items()})
    mk5 = markers_v5(T, T.pair_s)
    T["mk5"] = chain_adopt(T, mk5)
    T = T.join(assign_v5(T, lib, sig, S, slots))
    print(T.groupby("domain").agg(lo_ok=("lo_ok", "first"), anchor=("anchor", "first")).to_string())
    return T
