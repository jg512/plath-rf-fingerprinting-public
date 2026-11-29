"""From the release folder to the submission CSV in one command.

    python -m plathfp.run --data release --out submission.csv --workers 2

Stages:
    1 features   raw I/Q windows -> per-window and per-segment features        (features.py)
    2 testraw    raw I/Q test segments -> D02 line in Hz, harmonic pair,
                 carrier wander and chains of the segments with the 114.8 Hz tone (features.py)
    3 evidence   segment tables, marker classes                                (tables.py)
    4 decide     decisions and the calibrated unknown score                    (rules.py, score.py)
    5 cluster    cluster column for the unknown segments, CSV written          (clusters.py, submission.py)

Every intermediate file goes to the work folder (``--work``), and ``manifest.json``
there records timings, library versions and a SHA-256 per file. ``--stages`` reruns
single stages on an existing work folder. ``--clusters path/to/module.py[:function]``
replaces the cluster method (stage 5 only). ``--limit K`` keeps the first K segments
per device/receiver (train, val) and per test domain, for a quick dry run; its CSV
covers only those test windows.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # one core per process; parallelism comes from --workers

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402

from . import clusters, features, rules, score, submission, tables  # noqa: E402
from .io import SPLITS, load_meta  # noqa: E402

STAGES = ("features", "testraw", "evidence", "decide", "cluster")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Log:
    """Stage timings and written files, saved as work/manifest.json."""

    def __init__(self, work: Path, args: argparse.Namespace):
        self.path = work / "manifest.json"
        old = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.m = {"args": {k: str(v) for k, v in vars(args).items()},
                  "versions": {"python": platform.python_version(), "numpy": np.__version__,
                               "scipy": scipy.__version__, "pandas": pd.__version__},
                  "stages": old.get("stages", {})}

    def stage(self, name: str, seconds: float, files: list[Path], **info) -> None:
        self.m["stages"][name] = {"seconds": round(seconds, 1), "limit": self.m["args"]["limit"], **info,
                                  "files": {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                                            for p in files if p.exists()}}
        self.path.write_text(json.dumps(self.m, indent=1))
        print(f"[{name}] done in {seconds:.1f} s", flush=True)


def stage_features(a, metas, work, log) -> None:
    for split, meta in metas.items():
        t = time.time()
        info = features.run_split(a.data, split, meta, work, a.workers)
        files = [work / f"{n}_{split}.{e}" for n, e in (("bank", "npy"), ("fm", "npz"), ("drift", "npy"), ("iq", "npz"))]
        log.stage(f"1_features_{split}", time.time() - t, files, workers=a.workers, **info)


def stage_testraw(a, metas, work, log) -> None:
    t = time.time()
    info = features.run_test_evidence(a.data, metas["test"], work, a.workers)
    log.stage("2_testraw", time.time() - t, [work / f"{n}_test.pkl" for n in ("lineseg", "pairs", "wander")],
              workers=a.workers, **info)


def stage_evidence(a, metas, work, log) -> None:
    t = time.time()
    G, T = tables.run(metas, work)
    files = [work / f"{n}_{s}.pkl" for n in ("driftseg", "iqfeat", "hifloor") for s in metas]
    files += [work / "segments_trainval.pkl", work / "segments_test.pkl"]
    log.stage("3_evidence", time.time() - t, files, labelled_segments=len(G), test_segments=len(T),
              markers=T.mk.value_counts().to_dict())


def stage_decide(a, metas, work, log) -> None:
    G = pd.read_pickle(work / "segments_trainval.pkl")
    T = pd.read_pickle(work / "segments_test.pkl")
    t = time.time()
    T = rules.decide(G, T, metas["test"], work)
    T = score.score(G, T)
    T.to_pickle(work / "scored_test.pkl")
    pd.set_option("display.width", 200)
    print(pd.crosstab(T.domain, T.pred))
    log.stage("4_decide", time.time() - t, [work / "scored_test.pkl"], pred=T.pred.value_counts().to_dict())


def stage_cluster(a, metas, work, log) -> None:
    G = pd.read_pickle(work / "segments_trainval.pkl")
    T = pd.read_pickle(work / "scored_test.pkl")
    t = time.time()
    T["cluster"] = clusters.cluster_column(T, G, clusters.load_cluster_fn(a.clusters))
    cols = ["domain", "receiver", "cfo_hz", "mk", "mk_final", "pred", "unknown_score", "rel_ppm", "d03_by", "cluster"]
    T[cols].rename_axis("transmission_id").to_csv(work / "decisions_test.csv")
    rows = submission.write(T, metas["test"], a.out)
    log.stage("5_cluster", time.time() - t, [work / "decisions_test.csv", Path(a.out)], rows=len(rows),
              clusters=a.clusters or "default", unknown_clusters=int(T.cluster.replace("", np.nan).nunique()))
    print(f"wrote {a.out} ({len(rows)} rows)")


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m plathfp.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("release"), help="release folder (train/ val/ test/)")
    ap.add_argument("--out", type=Path, default=Path("submission.csv"), help="submission CSV to write")
    ap.add_argument("--work", type=Path, default=Path("work"), help="cache folder for all stage files")
    ap.add_argument("--workers", type=int, default=1, help="processes for stages 1 and 2 (results do not depend on it)")
    ap.add_argument("--limit", type=int, default=None, help="dry run: first K segments per group")
    ap.add_argument("--stages", default=None, help=f"comma list out of {','.join(STAGES)} (default: all)")
    ap.add_argument("--clusters", default=None, help="path/to/module.py[:function] replacing the default cluster method")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse(argv)
    stages = a.stages.split(",") if a.stages else list(STAGES)
    if not set(stages) <= set(STAGES):
        raise SystemExit(f"unknown stage in {a.stages}; choose from {STAGES}")
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    metas = {s: load_meta(a.data, s, a.limit)[1] for s in SPLITS}
    print("windows per split:", {s: len(m) for s, m in metas.items()}, flush=True)
    log = Log(a.work, a)
    t0 = time.time()
    fns = {"features": stage_features, "testraw": stage_testraw, "evidence": stage_evidence,
           "decide": stage_decide, "cluster": stage_cluster}
    for name in STAGES:
        if name in stages:
            fns[name](a, metas, a.work, log)
    print(f"total {time.time() - t0:.0f} s; manifest in {log.path}")


if __name__ == "__main__":
    main()
