"""PatchCamelyon (PCam): checksum, decompression, labels, slide ids, subsets, per-slide stain (P5).

Source: https://github.com/basveeling/pcam (data CC0). Cite Veeling et al. 2018 (arXiv:1806.03962)
and Ehteshami Bejnordi et al., JAMA 2017 (Camelyon16). 96 x 96 RGB patches; the label is positive
when the centre 32 x 32 region contains tumour. Predefined splits have no slide (WSI) overlap.
"""
from __future__ import annotations

import gzip
import hashlib
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from stain import describe, macenko_from_od, tissue_od_sample

SPLITS = {"train": 262144, "valid": 32768, "test": 32768}
MD5 = {  # PCam GitHub table, with its valid/test entries interchanged: the files that Zenodo record 2546921
         # serves as valid (806.0 MB) and test (800.9 MB) carry the checksums the table lists for the other split,
         # and torchvision's PCAM class assigns them the same way. Training files are as listed.
    "camelyonpatch_level_2_split_train_x.h5.gz": "1571f514728f59376b705fc836ff4b63",
    "camelyonpatch_level_2_split_train_y.h5.gz": "35c2d7259d906cfc8143347bb8e05be7",
    "camelyonpatch_level_2_split_valid_x.h5.gz": "d5b63470df7cfa627aeec8b9dc0c066e",
    "camelyonpatch_level_2_split_valid_y.h5.gz": "2b85f58b927af9964a4c15b8f7e8f179",
    "camelyonpatch_level_2_split_test_x.h5.gz": "d8c2d60d490dbd479f8199bdfa0cf6ec",
    "camelyonpatch_level_2_split_test_y.h5.gz": "60a7035772fbdb7f34eb86d4420cf66a",
    "camelyonpatch_level_2_split_train_meta.csv": "5a3dd671e465cfd74b5b822125e65b0a",
    "camelyonpatch_level_2_split_valid_meta.csv": "67589e00a4a37ec317f2d1932c7502ca",
    "camelyonpatch_level_2_split_test_meta.csv": "3455fd69135b66734e1008f3af684566",
}


def fname(split: str, part: str) -> str:
    return f"camelyonpatch_level_2_split_{split}_{part}"


def md5sum(path: Path, block: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(root: str | Path, md5_table: dict | None = None) -> pd.DataFrame:
    """Check each published file that is present (.h5.gz or meta .csv) against its MD5."""
    root, table = Path(root), (md5_table or MD5)
    rows = []
    for name, ref in table.items():
        p = root / name
        h5 = root / name[:-3] if name.endswith(".gz") else None
        if p.exists():
            got = md5sum(p)
            rows.append(dict(file=name, present=True, md5_ok=(got == ref), note=""))
        elif h5 is not None and h5.exists():
            rows.append(dict(file=name, present=False, md5_ok=None, note="only the decompressed .h5 is present"))
        else:
            rows.append(dict(file=name, present=False, md5_ok=None, note="missing"))
    return pd.DataFrame(rows)


def decompress(root: str | Path) -> list[str]:
    """Decompress every *.h5.gz that has no .h5 yet (streams; never loads a file into memory)."""
    root, done = Path(root), []
    for gz in sorted(root.glob("*.h5.gz")):
        out = gz.with_suffix("")
        if not out.exists():
            tmp = out.with_suffix(".h5.part")
            with gzip.open(gz, "rb") as fi, open(tmp, "wb") as fo:
                shutil.copyfileobj(fi, fo, length=1 << 24)
            tmp.rename(out)
            done.append(out.name)
    return done


def labels(root: str | Path, split: str) -> np.ndarray:
    with h5py.File(Path(root) / fname(split, "y.h5"), "r") as f:
        return np.asarray(f["y"]).reshape(-1).astype(int)


def slide_ids(root: str | Path, split: str) -> np.ndarray | None:
    """Camelyon16 slide name for each patch, from the meta CSV (column containing 'wsi')."""
    p = Path(root) / fname(split, "meta.csv")
    if not p.exists():
        return None
    meta = pd.read_csv(p)
    col = next((c for c in meta.columns if "wsi" in c.lower()), None)
    return None if col is None else meta[col].astype(str).values


def check_split(root: str | Path, split: str, expected: int | None = None) -> dict:
    y = labels(root, split)
    with h5py.File(Path(root) / fname(split, "x.h5"), "r") as f:
        shape, dtype = f["x"].shape, str(f["x"].dtype)
    w = slide_ids(root, split)
    exp = SPLITS[split] if expected is None else expected
    return dict(split=split, n=len(y), expected=exp, count_ok=(len(y) == exp == shape[0]),
                x_shape=str(shape), x_dtype=dtype, positive_share=round(float(y.mean()), 4),
                n_slides=(None if w is None else int(len(set(w)))))


def slide_overlap(root: str | Path) -> dict:
    ids = {s: slide_ids(root, s) for s in SPLITS}
    if any(v is None for v in ids.values()):
        return {"available": False}
    sets = {s: set(v) for s, v in ids.items()}
    return {"available": True, "train_valid": len(sets["train"] & sets["valid"]),
            "train_test": len(sets["train"] & sets["test"]), "valid_test": len(sets["valid"] & sets["test"])}


def subset(root: str | Path, split: str, n: int, seed: int = 2026) -> pd.DataFrame:
    """Class-balanced random subset of a predefined split (indices sorted for fast HDF5 reads)."""
    y = labels(root, split)
    w = slide_ids(root, split)
    rng = np.random.default_rng(seed + {"train": 0, "valid": 1, "test": 2}[split])
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), n // 2, replace=False) for c in (0, 1)])
    idx.sort()
    return pd.DataFrame({"split": split, "index": idx, "y": y[idx], "wsi": (w[idx] if w is not None else "unknown")})


def stain_per_slide(root: str | Path, sub: pd.DataFrame, px_per_patch: int = 500, seed: int = 2026) -> pd.DataFrame:
    """One Macenko matrix per slide, pooled over that slide's patches in the subset."""
    rng = np.random.default_rng(seed)
    rows = []
    for split, s in sub.groupby("split"):
        with h5py.File(Path(root) / fname(split, "x.h5"), "r") as f:
            X = f["x"]
            for wsi, g in s.groupby("wsi"):
                pool = [tissue_od_sample(X[int(i)], px_per_patch, rng) for i in g["index"]]
                OD = np.concatenate(pool)
                try:
                    V = macenko_from_od(OD)
                    rows.append(dict(split=split, wsi=wsi, n_patches=len(g), n_pixels=len(OD), **describe(V)))
                except ValueError as e:
                    rows.append(dict(split=split, wsi=wsi, n_patches=len(g), n_pixels=len(OD), error=str(e)))
    return pd.DataFrame(rows)
