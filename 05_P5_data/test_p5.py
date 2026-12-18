"""Tests for the P5 data pipeline on mock BreakHis and PCam layouts (python -m pytest -q test_p5.py)."""
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from PIL import Image

import breakhis as bh
import pcam
import stain

RNG = np.random.default_rng(7)
V_REF = np.c_[stain.RUIFROK_H, stain.RUIFROK_E]


def tissue(rng, h, w):
    """Small synthetic H&E image: nuclei (H) on stroma (E), Beer-Lambert rendering."""
    H = np.full((h, w), 0.1)
    E = 0.25 + 0.3 * rng.random((h, w))
    yy, xx = np.mgrid[:h, :w]
    for _ in range(max(3, h * w // 400)):
        cy, cx, r = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(2, 5)
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        H[m] = rng.uniform(0.6, 1.1); E[m] *= 0.4
    OD = np.einsum("ij,jrc->rci", V_REF, np.stack([H, E]))
    return np.clip(np.round(255 * 10 ** (-OD) - 1), 0, 255).astype(np.uint8)


PATIENTS = [("B", "A", "14-22549AB"), ("B", "F", "14-14134"), ("B", "PT", "14-21998CD"), ("B", "TA", "14-3411F"),
            ("M", "DC", "14-2523"), ("M", "DC", "14-4364"), ("M", "DC", "14-11520"), ("M", "LC", "14-12204"),
            ("M", "MC", "14-13418DE"), ("M", "PC", "14-9146")]
FOLDER = {"A": "adenosis", "F": "fibroadenoma", "PT": "phyllodes_tumor", "TA": "tubular_adenoma",
          "DC": "ductal_carcinoma", "LC": "lobular_carcinoma", "MC": "mucinous_carcinoma", "PC": "papillary_carcinoma"}


@pytest.fixture(scope="module")
def mock_breakhis(tmp_path_factory):
    root = tmp_path_factory.mktemp("data") / "BreaKHis_v1"
    for lab, typ, pid in PATIENTS:
        cls = "benign" if lab == "B" else "malignant"
        for mag in (40, 100):
            d = root / "histology_slides" / "breast" / cls / "SOB" / FOLDER[typ] / f"SOB_{lab}_{typ}_{pid}" / f"{mag}X"
            d.mkdir(parents=True, exist_ok=True)
            for s in range(1, 4):
                Image.fromarray(tissue(RNG, 46, 70)).save(d / f"SOB_{lab}_{typ}-{pid}-{mag}-{s:03d}.png")
    # one byte-identical duplicate inside a patient, and one file that does not follow the naming rule
    first = next(root.rglob("SOB_B_A-14-22549AB-40-001.png"))
    shutil.copy(first, first.with_name("SOB_B_A-14-22549AB-40-009.png"))
    Image.fromarray(tissue(RNG, 46, 70)).save(root / "readme_preview.png")
    return root


def test_scan_and_validate(mock_breakhis):
    man, unparsed = bh.scan(mock_breakhis)
    assert len(man) == 10 * 2 * 3 + 1
    assert unparsed == ["readme_preview.png"]
    assert man.patient_id.nunique() == 10
    assert set(man.magnification) == {40, 100}
    checks = pd.DataFrame(bh.validate(man, unparsed)).set_index("check")
    assert checks.loc["Byte-identical duplicate images", "found"] == "2"
    assert checks.loc["Patients with more than one class label", "status"] == "PASS"
    assert checks.loc["Unparsed PNG files", "status"] == "CHECK"


def test_patient_folds_are_disjoint_and_stratified(mock_breakhis):
    man, _ = bh.scan(mock_breakhis, with_hash=False)
    folds = bh.patient_folds(man, n_splits=2, n_holdout=3)
    assert folds.patient_id.is_unique and set(folds.fold) == {0, 1}
    for k in (0, 1):
        assert set(folds[folds.fold == k].label) == {"B", "M"}
    for r in (1, 2, 3):
        assert (folds[f"holdout_{r}"] == "test").sum() == 3       # 30 % of 10 patients
    m = man.merge(folds[["patient_id", "fold"]], on="patient_id")
    assert m.groupby("patient_id").fold.nunique().max() == 1      # every image of a patient in one fold


def test_stain_per_patient_and_fold(mock_breakhis):
    man, _ = bh.scan(mock_breakhis, with_hash=False)
    folds = bh.patient_folds(man, n_splits=2, n_holdout=1)
    st, samples = bh.stain_per_patient(mock_breakhis, man, px_per_image=500)
    assert len(st) == 10 and st.angle_h_to_ruifrok.max() < 6 and st.angle_e_to_ruifrok.max() < 6
    sf = bh.stain_per_fold(folds, samples)
    assert len(sf) == 2 and sf.angle_h_to_ruifrok.max() < 6


@pytest.fixture(scope="module")
def mock_pcam(tmp_path_factory):
    root = tmp_path_factory.mktemp("data") / "pcam"
    root.mkdir()
    sizes = {"train": 40, "valid": 20, "test": 20}
    table = {}
    for split, n in sizes.items():
        x = np.stack([tissue(RNG, 96, 96) for _ in range(n)])
        y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(np.uint8)[RNG.permutation(n)].reshape(n, 1, 1, 1)
        for part, arr in (("x", x), ("y", y)):
            h5 = root / pcam.fname(split, f"{part}.h5")
            with h5py.File(h5, "w") as f:
                f.create_dataset(part, data=arr)
            with open(h5, "rb") as fi, gzip.open(str(h5) + ".gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            h5.unlink()
            table[h5.name + ".gz"] = pcam.md5sum(Path(str(h5) + ".gz"))
        wsi = [f"camelyon16_{split}_{i % 4:03d}" for i in range(n)]
        pd.DataFrame({"coord_y": 0, "coord_x": 0, "tumor_patch": y.ravel() > 0, "center_tumor_patch": y.ravel() > 0,
                      "wsi": wsi}).to_csv(root / pcam.fname(split, "meta.csv"))
    return root, table, sizes


def test_pcam_pipeline(mock_pcam):
    root, table, sizes = mock_pcam
    ver = pcam.verify(root, md5_table=table)
    assert ver.md5_ok.all()
    assert len(pcam.decompress(root)) == 6 and pcam.decompress(root) == []
    for s, n in sizes.items():
        c = pcam.check_split(root, s, expected=n)
        assert c["count_ok"] and c["positive_share"] == 0.5 and c["n_slides"] == 4
    assert pcam.slide_overlap(root) == {"available": True, "train_valid": 0, "train_test": 0, "valid_test": 0}
    sub = pcam.subset(root, "train", 10)
    assert len(sub) == 10 and sub.y.sum() == 5 and sub["index"].is_monotonic_increasing
    st = pcam.stain_per_slide(root, sub, px_per_patch=300)
    assert st.angle_h_to_ruifrok.max() < 6


def test_md5_mismatch_is_reported(mock_pcam):
    root, table, _ = mock_pcam
    bad = {k: "0" * 32 for k in table}
    assert not pcam.verify(root, md5_table=bad).md5_ok.fillna(True).any()


def test_prepare_end_to_end(mock_breakhis, mock_pcam, tmp_path):
    data = mock_breakhis.parent
    shutil.copytree(mock_pcam[0], data / "pcam", dirs_exist_ok=True)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "p5_prepare.py", "--data", str(data), "--out", str(out),
                        "--pcam-train", "10", "--pcam-valid", "6", "--pcam-test", "6"],
                       capture_output=True, text=True, cwd=Path(__file__).parent)
    assert r.returncode == 0, r.stderr
    log = json.loads((out / "p5_log.json").read_text())
    assert log["breakhis"]["patients"] == 10 and log["pcam"]["subset_sizes"] == {"train": 10, "valid": 6, "test": 6}
    for f in ("breakhis_manifest.csv", "breakhis_checks.csv", "breakhis_folds.csv", "breakhis_fold_summary.csv",
              "breakhis_stain_per_patient.csv", "breakhis_stain_per_fold.csv", "pcam_checksums.csv",
              "pcam_checks.csv", "pcam_subset.csv", "pcam_stain_per_slide.csv"):
        assert (out / f).exists(), f
