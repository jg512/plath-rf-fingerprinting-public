# plath-rf-fingerprinting

Tell five handheld FM radios apart, and from radios never seen before, using physical
traits of their signal: the crystal offset relative to an anchor radio, a private
spectral line, slow carrier wander, CTCSS settings and idle noise floors. Written for
the PLATH RF fingerprinting challenge at EDTH Berlin 2026 (Team ATM).

This README is a stub. Method, results, limits and declarations will be in `docs/`.

## Install

```bash
pip install -e .            # numpy, scipy, pandas
pip install -e ".[test]"    # plus pytest
```

## Run

The challenge data is not part of this repository. With the organisers' release
unpacked to `release/` (folders `train/`, `val/`, `test/`):

```bash
python -m plathfp.run --data release --out submission.csv --workers 2
```

Without the data, the same command runs on a small synthetic release:

```bash
python examples/synthetic_radios.py
```

## Test

```bash
python -m pytest -q             # synthetic signals only, a few seconds
python -m pytest -q -m slow     # whole pipeline on a synthetic release, about a minute
```

## Layout

| Path | What |
|---|---|
| `plathfp/` | the pipeline: features, evidence tables, decision rules, unknown score, clusters |
| `tests/` | tests on synthetic signals, no challenge data needed |
| `examples/` | synthetic release and a full run on it |
| `experiments/` | side studies kept for the record |
| `starter/` | code files of the organisers' starter kit, unmodified (their MIT licence) |
| `docs/assets/` | figures |

## Licence

MIT, see `LICENSE`. The organisers' code keeps its own notice, see `NOTICE` and
`starter/LICENSE`. The dataset belongs to the organisers and has its own terms.
