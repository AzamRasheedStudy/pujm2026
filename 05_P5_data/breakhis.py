"""BreakHis: manifest, integrity checks, patient-wise splits, per-patient stain matrices (P5).

Source: Spanhol et al., IEEE TBME 63(7):1455-1462, 2016. Archive BreaKHis_v1.tar.gz.
File names follow <PROCEDURE>_<CLASS>_<TYPE>-<YEAR>-<SLIDE>-<MAG>-<SEQ>.png,
e.g. SOB_B_TA-14-4659-40-001.png. Patient id = <YEAR>-<SLIDE> (82 patients).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from stain import describe, macenko_from_od, tissue_od_sample

NAME = re.compile(r"^(?P<procedure>[A-Z]+)_(?P<label>[BM])_(?P<tumor_type>[A-Z]+)-(?P<year>\d{2})-"
                  r"(?P<slide>[0-9A-Z]+)-(?P<magnification>\d{2,3})-(?P<seq>\d+)\.png$", re.IGNORECASE)

# Published reference values (Spanhol et al. 2016, Tables II-IV; UFPR page)
PUBLISHED = {
    "images": 7909, "benign_images": 2480, "malignant_images": 5429,
    "patients": 82, "benign_patients": 24, "malignant_patients": 58,
    "by_magnification": {40: (625, 1370), 100: (644, 1437), 200: (623, 1390), 400: (588, 1232)},
    "patients_by_type": {"A": 4, "F": 10, "PT": 7, "TA": 3, "DC": 38, "LC": 5, "MC": 9, "PC": 6},
    "image_size": (700, 460),
}
TYPE_NAMES = {"A": "adenosis", "F": "fibroadenoma", "PT": "phyllodes tumor", "TA": "tubular adenoma",
              "DC": "ductal carcinoma", "LC": "lobular carcinoma", "MC": "mucinous carcinoma", "PC": "papillary carcinoma"}


def _md5(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(root: str | Path, with_hash: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Walk `root` for PNG files; return (manifest, unparsed file names)."""
    root = Path(root)
    rows, unparsed = [], []
    for p in sorted(root.rglob("*.png")):
        m = NAME.match(p.name)
        if not m:
            unparsed.append(str(p.relative_to(root)))
            continue
        d = m.groupdict()
        with Image.open(p) as im:
            w, h = im.size
            mode = im.mode
        rows.append(dict(path=str(p.relative_to(root)).replace("\\", "/"), filename=p.name,
                         procedure=d["procedure"].upper(), label=d["label"].upper(),
                         y=int(d["label"].upper() == "M"), tumor_type=d["tumor_type"].upper(),
                         patient_id=f"{d['year']}-{d['slide'].upper()}", magnification=int(d["magnification"]),
                         seq=int(d["seq"]), width=w, height=h, mode=mode,
                         md5=_md5(p) if with_hash else ""))
    return pd.DataFrame(rows), unparsed


def validate(man: pd.DataFrame, unparsed: list[str]) -> list[dict]:
    """Integrity checks against the published description. Each row: check, expected, found, status."""
    out = []
    def add(check, expected, found, ok=None, note=""):
        out.append(dict(check=check, expected=str(expected), found=str(found),
                        status=("PASS" if (ok if ok is not None else expected == found) else "CHECK"), note=note))
    pts = man.groupby("patient_id").agg(label=("label", "nunique"), lab=("label", "first"),
                                        types=("tumor_type", "nunique"), type=("tumor_type", "first"))
    add("Total images", PUBLISHED["images"], len(man))
    add("Benign images", PUBLISHED["benign_images"], int((man.label == "B").sum()))
    add("Malignant images", PUBLISHED["malignant_images"], int((man.label == "M").sum()))
    add("Patients", PUBLISHED["patients"], len(pts))
    add("Benign patients", PUBLISHED["benign_patients"], int((pts.lab == "B").sum()))
    add("Malignant patients", PUBLISHED["malignant_patients"], int((pts.lab == "M").sum()))
    for mag, (b, m) in PUBLISHED["by_magnification"].items():
        sub = man[man.magnification == mag]
        add(f"{mag}X benign / malignant", f"{b} / {m}",
            f"{int((sub.label == 'B').sum())} / {int((sub.label == 'M').sum())}",
            note="Published 40X benign count is 625 in the paper and 652 on the UFPR page" if mag == 40 else "")
    for t, n in PUBLISHED["patients_by_type"].items():
        add(f"Patients with type {t} ({TYPE_NAMES[t]})", n, int((pts.type == t).sum()))
    add("Patients with more than one class label", 0, int((pts.label > 1).sum()))
    add("Patients with more than one tumour type", 0, int((pts.types > 1).sum()),
        note="Grouping is by patient id, so such patients still stay in one fold")
    sizes = man.groupby(["width", "height"]).size()
    add("Images of size 700 x 460", len(man), int(sizes.get((700, 460), 0)),
        note="Other sizes: " + ", ".join(f"{w}x{h}: {n}" for (w, h), n in sizes.items() if (w, h) != (700, 460)))
    add("Images not RGB", 0, int((man["mode"] != "RGB").sum()))
    add("Unparsed PNG files", 0, len(unparsed))
    if man.md5.str.len().gt(0).all():
        dup = man[man.duplicated("md5", keep=False)]
        cross = dup.groupby("md5").patient_id.nunique().gt(1).sum() if len(dup) else 0
        add("Byte-identical duplicate images", 0, len(dup))
        add("Duplicates shared across patients", 0, int(cross))
    return out


def patient_folds(man: pd.DataFrame, n_splits: int = 5, n_holdout: int = 5, seed: int = 2026) -> pd.DataFrame:
    """Per-patient fold table.

    fold:        outer fold 0..n_splits-1 (StratifiedKFold on patients, stratified by class)
    holdout_r:   Spanhol-style protocol, 70 % train / 30 % test of patients, repetition r = 1..n_holdout
    """
    pts = man.groupby("patient_id").agg(label=("label", "first"), tumor_type=("tumor_type", "first"),
                                        n_images=("path", "size")).reset_index().sort_values("patient_id")
    y = (pts.label == "M").astype(int).values
    pts["fold"] = -1
    for k, (_, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(pts, y)):
        pts.iloc[te, pts.columns.get_loc("fold")] = k
    sss = StratifiedShuffleSplit(n_splits=n_holdout, test_size=0.3, random_state=seed)
    for r, (tr, te) in enumerate(sss.split(pts, y), start=1):
        col = np.array(["train"] * len(pts), dtype=object)
        col[te] = "test"
        pts[f"holdout_{r}"] = col
    return pts.reset_index(drop=True)


def fold_summary(man: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    m = man.merge(folds[["patient_id", "fold"]], on="patient_id")
    g = m.groupby("fold")
    return pd.DataFrame({
        "patients": folds.groupby("fold").size(),
        "benign_patients": folds[folds.label == "B"].groupby("fold").size(),
        "malignant_patients": folds[folds.label == "M"].groupby("fold").size(),
        "images": g.size(),
        "malignant_image_share": g.y.mean().round(3),
        "tumour_types": folds.groupby("fold").tumor_type.apply(lambda s: ", ".join(f"{k}:{v}" for k, v in s.value_counts().sort_index().items())),
    }).fillna(0).reset_index()


def stain_per_patient(root: str | Path, man: pd.DataFrame, px_per_image: int = 4000, seed: int = 2026,
                      keep_samples: bool = True):
    """One Macenko matrix per patient from pooled tissue pixels of all its images (all magnifications)."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    rows, samples = [], {}
    for pid, sub in man.groupby("patient_id"):
        pool = []
        for rel in sub.path:
            with Image.open(root / rel) as im:
                pool.append(tissue_od_sample(np.asarray(im.convert("RGB")), px_per_image, rng))
        OD = np.concatenate(pool)
        V = macenko_from_od(OD)
        rows.append(dict(patient_id=pid, n_images=len(sub), n_pixels=len(OD), **describe(V)))
        if keep_samples:
            samples[pid] = OD[rng.choice(len(OD), min(len(OD), 20000), replace=False)]
    return pd.DataFrame(rows), samples


def stain_per_fold(folds: pd.DataFrame, samples: dict) -> pd.DataFrame:
    """Reference stain matrix per outer fold, from the training patients' pooled pixels only."""
    rows = []
    for k in sorted(folds.fold.unique()):
        train = folds.loc[folds.fold != k, "patient_id"]
        V = macenko_from_od(np.concatenate([samples[p] for p in train if p in samples]))
        rows.append(dict(fold=int(k), n_train_patients=len(train), **describe(V)))
    return pd.DataFrame(rows)
