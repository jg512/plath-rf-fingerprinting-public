"""Reading the release: windows, metadata and the 5 s segment key.

``load_split`` and ``to_complex`` are taken from the organisers' starter kit
(starter/load.py, MIT licence, Copyright (c) 2026 Plath GmbH & Co. KG, see
starter/LICENSE). The only change is that ``load_split`` opens the array through
``open_X``. Everything else in this file is ours.

``open_X`` saves disk space: the release tar holds the 2.6 GB of ``X.npy`` arrays
uncompressed, so they can be memory-mapped straight out of the tar. A small JSON file
``X.npy.tarref`` next to ``meta.csv`` says where the array sits in the tar;
``write_tarref`` creates it.
"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def open_X(path: str | Path) -> np.ndarray:
    """Memory-map ``X.npy``, or the array inside the release tar if ``X.npy.tarref`` exists.

    The tarref holds the tar path, data offset, shape and dtype, so the arrays never have
    to be unpacked.
    """
    path = Path(path)
    if path.exists():
        return np.load(path, mmap_mode="r")
    ref = json.loads(Path(str(path) + ".tarref").read_text())
    return np.memmap(ref["tar"], dtype=ref["dtype"], mode="r", offset=ref["offset"],
                     shape=tuple(ref["shape"]), order="F" if ref["fortran"] else "C")


def write_tarref(tar: str | Path, member: str, out: str | Path) -> dict:
    """Write the ``X.npy.tarref`` file that lets ``open_X`` read an array inside a tar.

    Args:
        tar: uncompressed tar archive.
        member: name of the ``.npy`` file inside the archive, e.g. "release/train/X.npy".
        out: where to write the reference, e.g. "release/train/X.npy.tarref".

    Returns:
        The reference that was written.
    """
    with tarfile.open(tar, "r:") as t:
        info = t.getmember(member)
        f = t.extractfile(info)
        version = np.lib.format.read_magic(f)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read_header(f)
        ref = {"tar": str(Path(tar).resolve()), "offset": info.offset_data + f.tell(), "shape": list(shape),
               "dtype": dtype.str, "fortran": bool(fortran)}
    Path(out).write_text(json.dumps(ref))
    return ref


def load_split(root: str | Path, split: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Load one split ("train", "val" or "test").

    Returns:
        X: int16 array (N, L, 2), memory-mapped (cheap to open, read on access).
        meta: one row per window; ``meta.idx[i] == i``.
    """
    root = Path(root) / split
    X = open_X(root / "X.npy")
    meta = pd.read_csv(root / "meta.csv")
    if "run" in meta:
        meta["run"] = meta["run"].astype("Int64")      # run number as integer (1, not 1.0)
    if len(meta) != len(X) or not (meta.idx.to_numpy() == np.arange(len(X))).all():
        raise ValueError(f"{root}: meta.csv is not aligned with X.npy")
    return X, meta


def to_complex(X: np.ndarray) -> np.ndarray:
    """int16 I/Q (..., 2) -> complex64 (...).

    I and Q are each scaled to [-1, 1] (every transmission is normalised to its peak
    component), so the magnitude |z| is at most sqrt(2).
    """
    X = np.asarray(X, dtype=np.float32)
    return ((X[..., 0] + 1j * X[..., 1]) / 32767.0).astype(np.complex64)


def segment_key(meta: pd.DataFrame, split: str) -> pd.Series:
    """5 s segment id per window.

    Test windows already come in 5 s segments (``transmission_id``). Train and val
    transmissions are longer and are cut into blocks of 10 windows.
    """
    if split == "test":
        return meta.transmission_id
    return meta.transmission_id + "_" + (meta.window_index // 10).astype(str)


def subset(meta: pd.DataFrame, split: str, limit: int) -> pd.DataFrame:
    """Keep the first ``limit`` segments per group, for dry runs.

    Groups are (label, receiver) for train and val and the domain (receiver x frequency)
    for test, so a dry run still sees every device and every test domain.
    """
    key = segment_key(meta, split)
    group = (meta.label + "_" + meta.receiver) if "label" in meta else (
        meta.receiver + "_" + meta.frequency_hz.astype(str))
    first = pd.DataFrame({"key": key, "group": group}).drop_duplicates("key").sort_values("key")
    keep = first.groupby("group").head(limit).key
    return meta[key.isin(set(keep))]


def load_meta(data: Path, split: str, limit: int | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """Memory-mapped windows and the (optionally reduced) metadata of one split.

    The returned meta has a fresh RangeIndex, so every per-window array the pipeline
    writes is aligned with its rows. The column ``idx`` still points into ``X``.
    """
    X, meta = load_split(data, split)
    if limit:
        meta = subset(meta, split, limit)
    return X, meta.reset_index(drop=True)
