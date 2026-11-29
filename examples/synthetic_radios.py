"""Build a small synthetic release and run the whole pipeline on it.

    python examples/synthetic_radios.py [--out DIR] [--workers N]

No challenge data is needed. The simulated radios have the same kinds of traits as the
real ones (see plathfp/synth.py): five known radios at 446 MHz in training, then a
later 446 MHz session and a 149 MHz session that also contain radios the library has
never seen. The script prints which label each simulated radio got.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from plathfp import run
from plathfp.synth import make_release


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("synthetic_release"), help="folder for data, work files and CSV")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    data = a.out / "release"
    if not (data / "test" / "meta.csv").exists():
        print("writing synthetic recordings (about 650 MB) ...", flush=True)
        make_release(data, seed=1, with_unstable_lo=True)
    run.main(["--data", str(data), "--out", str(a.out / "submission.csv"), "--work", str(a.out / "work"),
              "--workers", str(a.workers)])
    T = pd.read_pickle(a.out / "work" / "scored_test.pkl")
    T["offset_ppm"] = T.rel_ppm.round(1)
    print("\ndecisions per simulated emitter (offset to the anchor in ppm, marker class):")
    print(T.groupby(["domain", "offset_ppm", "mk_final"]).pred.agg(lambda p: p.value_counts().to_dict()).to_string())


if __name__ == "__main__":
    main()
