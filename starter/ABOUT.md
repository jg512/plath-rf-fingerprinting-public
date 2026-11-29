# Organisers' starter kit (code only)

These are the code files of the starter kit that PLATH handed out for the RF
fingerprinting challenge at EDTH Berlin 2026, unmodified: data loading (`load.py`),
the scoring code (`evaluate.py`), augmentation, two baselines and their tests.
They are under the MIT licence in `LICENSE` (Copyright (c) 2026 Plath GmbH & Co. KG).

Not included: the kit's README, the dataset and evaluation documents and the data
terms (`DATA_TERMS.md`, which `LICENSE` refers to). Those texts and the dataset itself
belong to the organisers and are not redistributed here.

The package `plathfp` does not import from this folder. `plathfp/metrics.py` is a copy
of `evaluate.py`, and `plathfp/io.py` contains `load_split` and `to_complex` from
`load.py`; both files say so at the top.
