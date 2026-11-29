"""What the pipeline knows about the five radios, learned from the labelled segments.

Three small pieces:

``Library`` holds one entry per device: its marker class (the class most of its
training segments show), Pluto idle floors, HackRF drift slope and short-term wander,
each as median and spread. A segment is compared only with devices of its own marker
class; among those the nearest diagonal-Mahalanobis signature wins.

``tone114_sigs`` holds finer signatures for the two radios that share the 114.8 Hz
tone, per receiver.

``slots_from_train`` gives the carrier offsets of D03 and D05 relative to D02 in ppm,
the "constellation" that test segments are placed in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .floors import FLOORS, HF

BASE = {"tone123": 0.05, "spur": 0.10, "tone114": 0.15, "plain": 0.35, "comb70": 0.90}
FLOOR_SD, SLOPE_SD, RES_SD, LLR_SD = 0.3, 3.0, 0.08, 0.05      # smallest spreads a signature may have
D05_OFF = {"pluto": -0.69, "hackrf": -0.69}   # D05 relative to D02 in ppm; one constellation for both receivers


class Library:
    """Device signatures and nearest-signature matching within a marker class.

    Args:
        tau: rejection distance on the Pluto; the HackRF has no usable threshold.
        v2: also use the short-term carrier wander on the HackRF, never reject a segment
            that carries the D02 line because of its floors, and apply the 149 MHz
            placement in ``_constellation``. The pipeline always sets it.
    """

    def __init__(self, tau: float = 1.5, v2: bool = False):
        self.tau = tau
        self.v2 = v2

    def fit(self, G: pd.DataFrame) -> "Library":
        self.dev = {}
        for d, g in G.groupby("label"):
            e = {"marker": g.mk.mode().iloc[0]}
            p = g[g.receiver == "pluto"]
            e["floor_mu"] = p[FLOORS].median().to_numpy()
            e["floor_sd"] = np.maximum(p[FLOORS].std().to_numpy(), 0.5)
            warm = g[(g.receiver == "hackrf") & (g.run > 1)]
            if len(warm) < 3:
                warm = g[g.receiver == "hackrf"]
            e["slope_mu"], e["slope_sd"] = warm.slope.median(), max(warm.slope.std(), 3.0)
            h = g[g.receiver == "hackrf"]
            e["res_mu"], e["res_sd"] = h.lresid.median(), max(h.lresid.std(), 0.08)
            e["hp_mu"], e["hp_sd"] = g.hp_f50.median(), max(g.hp_f50.std(), 4.0)
            self.dev[d] = e
        return self

    def distance(self, X: pd.DataFrame, d: str) -> np.ndarray:
        e = self.dev[d]
        pl = (X.receiver == "pluto").to_numpy()
        hk = ~pl
        at446 = X.at446.to_numpy()
        n = len(X)
        dist = np.zeros(n)
        cnt = np.zeros(n)
        # Pluto idle floors, only at 446 MHz (149 MHz Pluto floors carry receiver spurs)
        F = X[FLOORS].to_numpy()
        zf = np.nansum(((F - e["floor_mu"]) / e["floor_sd"]) ** 2, 1)
        ok = pl & at446 & np.isfinite(F).all(1)
        dist[ok] += zf[ok]
        cnt[ok] += 3
        # HackRF drift slope (device warm-up behaviour), both sites
        zs = ((X.slope.to_numpy() - e["slope_mu"]) / e["slope_sd"]) ** 2
        ok = hk & np.isfinite(zs)
        dist[ok] += zs[ok]
        cnt[ok] += 1
        # HackRF short-term carrier wander (residual after the drift fit), both sites
        if self.v2:
            zr = ((X.lresid.to_numpy() - e["res_mu"]) / e["res_sd"]) ** 2
            ok = hk & np.isfinite(zr)
            dist[ok] += 2 * zr[ok]
            cnt[ok] += 2
        # the audio high-pass corner was tried here and dropped: it moved by 15 Hz at
        # the new site (content and talker), far outside its 4 Hz training spread
        out = np.sqrt(dist / np.maximum(cnt, 1))
        out[cnt == 0] = 0.75     # nothing measurable: neutral distance
        return out

    def _constellation(self, X, pred, score, best):
        """149 MHz (new site): anchor each domain on its D02 (spur) segments. Toneless
        segments at D02's own carrier offset cannot be D03 (D03 sits 0.72 ppm above D02,
        run-to-run std 0.01 ppm) and show no D02 line, so they are unknown. 70 Hz comb
        segments at the D03 slot (+0.4 to +1.4 ppm, allowing the +0.33 ppm retrace seen
        at 446 MHz later) are called D03 with a cautious score; elsewhere unknown.

        The pipeline calls ``predict`` only for segments with the 114.8 Hz tone, so none
        of these branches changes a result there; the method is kept because ``predict``
        runs it."""
        mk = X.mk.to_numpy()
        for dom in X.domain.unique():
            if "446" in dom:
                continue
            d = (X.domain == dom).to_numpy()
            anc = X.cfo_hz[d & (mk == "spur")].median()
            rel = (X.cfo_hz.to_numpy() - anc) / X.freq.to_numpy() * 1e6
            plain = d & (mk == "plain")
            pred[plain], score[plain] = "unknown", 0.7
            comb = d & (mk == "comb70")
            slot = comb & (rel > 0.4) & (rel < 1.4)
            pred[slot], score[slot] = "D03", 0.55
            pred[comb & ~slot], score[comb & ~slot] = "unknown", 0.9
            spur_far = d & (mk == "spur") & (pred != "unknown")
            score[spur_far] = np.where(best[spur_far] > self.tau, 0.6, score[spur_far])

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Nearest device of the same marker class, an unknown score and the distance."""
        pred = np.full(len(X), "unknown", dtype=object)
        score = np.full(len(X), 0.9)
        best = np.full(len(X), np.inf)
        for d, e in self.dev.items():
            cand = (X.mk == e["marker"]).to_numpy()
            if not cand.any():
                continue
            dist = self.distance(X, d)
            better = cand & (dist < best)
            pred[better], best[better] = d, dist[better]
        mk = X.mk.to_numpy()
        reject = (best > self.tau) & (X.receiver == "pluto").to_numpy()
        if self.v2:
            reject &= mk != "spur"          # D02 lines plus consistent CFO outweigh a floor mismatch
        pred[reject] = "unknown"
        known = pred != "unknown"
        base = np.array([BASE.get(m, 0.9) for m in mk])
        score[known] = base[known] + 0.4 * np.tanh(best[known] / 3.0)
        if self.v2:
            accepted_far = known & (best > self.tau)      # spur segments kept despite floors
            score[accepted_far] = 0.6
        # toneless segments at 149 MHz have no hardware check (Pluto floors unusable there)
        nocheck = known & (mk == "plain") & ~X.at446.to_numpy()
        score[nocheck] = 0.5
        if self.v2 and "domain" in X:
            self._constellation(X, pred, score, best)
            known = pred != "unknown"
        rejected = ~known & np.isfinite(best)
        score[~known] = np.where(mk[~known] == "comb70", 0.95, 0.85)
        score[rejected] = 0.5 + 0.4 * np.tanh(best[rejected] / 3.0)
        return pd.DataFrame({"pred": pred, "unknown_score": score, "dist": best}, index=X.index)


def rsd(x: np.ndarray) -> float:
    """Robust standard deviation (1.4826 x median absolute deviation); 0 for fewer than 2 values."""
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) > 1 else 0.0


def tone114_sigs(G: pd.DataFrame) -> dict:
    """Signature per (device, receiver) from the training segments with the 114.8 Hz tone.

    Notched floors (median, spread at least 0.3 dB), drift slope from the warm runs
    (robust spread at least 3 ppb/s) and log wander (robust spread at least 0.08) for
    the acceptance gate; mean and standard deviation (at least 0.05) of the log wander
    for the likelihood ratio between the two devices.
    """
    S = {}
    for (d, rx), g in G[G.mk == "tone114"].groupby(["label", "receiver"]):
        warm = g[g.run > 1] if (g.run > 1).sum() >= 3 else g
        S[(d, rx)] = {"f_mu": g[HF].median().to_numpy(), "f_sd": np.maximum(g[HF].std().to_numpy(), FLOOR_SD),
                      "s_mu": warm.slope.median(), "s_sd": max(rsd(warm.slope.to_numpy()), SLOPE_SD),
                      "r_mu": g.lresid.median(), "r_sd": max(rsd(g.lresid.to_numpy()), RES_SD),
                      "l_mu": g.lresid.mean(), "l_sd": max(g.lresid.std(), LLR_SD)}
    return S


def slots_from_train(G: pd.DataFrame) -> dict:
    """Median offset (ppm) of D03 and D05 relative to D02 over the training runs.

    Taken from the Pluto recordings and used for both receivers: the Pluto's training
    blocks are two minutes apart, while the HackRF values carry its LO drift between
    recording blocks (it read D05 at -0.28 ppm in training, which was that drift and not
    a different constellation). A run without D02 is anchored on D05 instead. Falls
    back to +0.72 and -0.69 ppm if a device is missing.

    Returns:
        {receiver: {"D03": ppm, "D05": ppm}}, the same centres for both receivers.
    """
    out = {}
    rel = {}
    src = "pluto" if (G.receiver == "pluto").any() else G.receiver.iloc[0]
    for rx, g in G[G.receiver == src].groupby("receiver"):
        for r, gr in g.groupby("run"):
            if (gr.label == "D02").any():
                anc = gr.cfo_hz[gr.label == "D02"].median()
            elif (gr.label == "D05").any():
                anc = gr.cfo_hz[gr.label == "D05"].median() - D05_OFF[rx] * gr.freq.iloc[0] / 1e6
            else:
                continue
            for d in ("D03", "D05"):
                v = ((gr.cfo_hz[gr.label == d] - anc) / gr.freq[gr.label == d] * 1e6).median()
                rel.setdefault(d, []).append(v)
    cen = {d: float(np.nanmedian(v)) for d, v in rel.items() if np.isfinite(v).any()}
    cen.setdefault("D03", 0.72)
    cen.setdefault("D05", -0.69)
    for rx in ("hackrf", "pluto"):
        out[rx] = dict(cen)
    return out
