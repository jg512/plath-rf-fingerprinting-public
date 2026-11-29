"""Stage 5: group the segments predicted unknown into emitters (the cluster column).

Default method (``emitter_clusters``): per domain, the unknown segments of one marker
class are sorted by their offset to the anchor and cut wherever two neighbours are
further apart than a gap (0.1 ppm on the Pluto at 149 MHz, 0.034 ppm on the HackRF at
149 MHz, 30 Hz at 446 MHz, twice that for the drifting radios with the 114.8 Hz
tone). This groups by nearness of the measured offsets, not by the order of the
segments in time. On the HackRF a toneless group with a broad bump at 3976 Hz in the
coarse spectrum is kept apart from flat ones. Groups of different domains are joined
when each is the other's best match within sqrt(s_a^2 + s_b^2 + 0.35^2) ppm, s being
the spread of the anchor segments in each domain.

On the challenge data this default grouped the unseen radios poorly; it is the weakest
part of the pipeline. Another method can be plugged in with
``python -m plathfp.run --clusters path/to/module.py[:function]``.
"""
from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd

from .score import RETRACE, mad


def rel_spread(T):
    """Robust spread of the anchor (line) segments' offsets per domain; 0.1 ppm with fewer than 3."""
    spread = {}
    for dom, g in T.groupby("domain"):
        a = g.rel_ppm[g.mk_final == "spur"]
        spread[dom] = float(mad(a)) if len(a) > 2 else 0.1
    return spread


def emitter_clusters(T, spread):
    """Cluster ids for the segments predicted unknown.

    Args:
        T: scored test table.
        spread: per-domain anchor spread from ``rel_spread``.

    Returns:
        (cluster id per unknown segment, table of the per-domain groups, list of the
        cross-domain links as (group a, group b, distance, tolerance)).
    """
    U = T[T.pred == "unknown"].copy()
    U["tl"] = U.mk_final.replace({"comb70": "plain", "weakline": "plain", "spur_chain": "spur"})
    # HackRF: a toneless segment with a broad Welch bump at 3976 Hz (sp3976 > 2 dB) but no
    # coherent line is a different signature from a flat one; on the Pluto the bump is
    # not bimodal
    U["sig_local"] = np.where((U.receiver == "hackrf") & (U.tl == "plain") & (U.sp3976 > 2), "bump", U.tl)
    local = pd.Series("", index=U.index, dtype=object)
    for (dom, m), g in U.groupby(["domain", "sig_local"]):
        if dom.startswith("pluto_149"):
            gap = 0.1
        elif dom.startswith("hackrf_149"):
            gap = 0.034
        else:
            gap = 30 / g.freq.iloc[0] * 1e6
        if m == "tone114":
            gap *= 2
        o = g.sort_values("rel_ppm")
        k = np.r_[0, np.cumsum(np.diff(o.rel_ppm.to_numpy()) > gap)]
        local[o.index] = [f"{dom}:{m}:{i}" for i in k]
    U["loc"] = local
    C = U.groupby("loc").agg(dom=("domain", "first"), mk=("tl", "first"), sigl=("sig_local", "first"), n=("rel_ppm", "size"),
                             rel=("rel_ppm", "median"), slope=("slope", "median"),
                             weak=("mk_final", lambda x: float((x == "weakline").mean())))
    C["sig"] = np.where(C.weak >= 0.3, "weakline", C.mk)
    parent = {c: c for c in C.index}

    def find(c):
        while parent[c] != c:
            c = parent[c]
        return c
    links = []
    for a in C.index:
        for dom_b in C.dom.unique():
            if dom_b == C.dom[a]:
                continue
            cand = C[(C.dom == dom_b) & (C.mk == C.mk[a])]
            if cand.empty:
                continue
            # a domain without anchor has no rel_ppm (only in --limit dry runs); nothing to link
            dist = (cand.rel - C.rel[a]).abs().dropna()
            if dist.empty:
                continue
            b = dist.idxmin()
            tol = np.sqrt(spread[C.dom[a]] ** 2 + spread[dom_b] ** 2 + RETRACE ** 2)
            back = C[(C.dom == C.dom[a]) & (C.mk == C.mk[a])]
            if dist[b] <= tol and (back.rel - C.rel[b]).abs().idxmin() == a:
                links.append((a, b, round(float(dist[b]), 3), round(float(tol), 3)))
                parent[find(a)] = find(b)
    roots = {c: find(c) for c in C.index}
    # largest cluster first; ties in size are broken by name, so the ids do not depend
    # on Python's string hash seed
    order = sorted(set(roots.values()), key=lambda r: (-C.n[[c for c in C.index if roots[c] == r]].sum(), r))
    names = {r: f"U{i + 1}" for i, r in enumerate(order)}
    C["cluster"] = [names[roots[c]] for c in C.index]
    return U["loc"].map(C.cluster), C, sorted(set(links))


def default_clusters(T: pd.DataFrame, G: pd.DataFrame | None = None) -> pd.Series:
    """The default cluster method (``emitter_clusters`` on the per-domain anchor spread).

    Args:
        T: scored test table.
        G: labelled segment table (not used here; part of the plug-in interface).

    Returns:
        Cluster id per unknown segment (index: transmission_id).
    """
    cl, _, _ = emitter_clusters(T, rel_spread(T))
    return cl


def load_cluster_fn(spec: str | None):
    """Cluster function from ``path/to/module.py[:function]`` (default function name: clusters).

    The function gets the scored test table T (one row per test segment, index
    transmission_id; columns include domain, receiver, freq, cfo_hz, rel_ppm, pred,
    unknown_score, mk_final, slope, lresid, sp3976, line_dev_hz, the floors) and, if it takes a
    second argument, the labelled table G. It returns a Series of cluster ids indexed by
    transmission_id. Ids are written only for segments predicted unknown; missing or NaN ids
    become an empty cluster field.

    Args:
        spec: module path with an optional ":function"; None for the default method.

    Returns:
        A callable (T, G) -> pd.Series.
    """
    if not spec:
        return default_clusters
    path, _, name = spec.partition(":")
    mod_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    fn = getattr(mod, name or "clusters")
    if len(inspect.signature(fn).parameters) >= 2:
        return fn
    return lambda T, G=None: fn(T)


def cluster_column(T: pd.DataFrame, G: pd.DataFrame, fn=default_clusters) -> pd.Series:
    """Cluster id per segment, empty for segments predicted known."""
    cl = pd.Series(fn(T, G)).reindex(T.index)
    cl = cl.where(T.pred == "unknown")
    return cl.map(lambda c: "" if pd.isna(c) else str(c))
