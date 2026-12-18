"""End-to-end test of P5 + P6 on mock data with a planted class signal (python -m pytest -q test_p6.py)."""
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

HERE = Path(__file__).resolve().parent
P5 = HERE.parent / "05_P5_data"
sys.path.insert(0, str(P5))
import stain  # noqa: E402

import methods as M  # noqa: E402

V = np.c_[stain.RUIFROK_H, stain.RUIFROK_E]


def tissue(rng, h, w, malignant):
    """Malignant: denser, larger nuclei with chromatin texture; benign: sparse small smooth nuclei."""
    H = np.full((h, w), 0.08)
    E = 0.3 + 0.25 * rng.random((h, w))
    yy, xx = np.mgrid[:h, :w]
    n = int(h * w / (250 if malignant else 700))
    for _ in range(n):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r = rng.uniform(3, 6) if malignant else rng.uniform(1.5, 3)
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        H[m] = rng.uniform(0.5, 1.0) * (1 + (0.4 * rng.standard_normal(m.sum()) if malignant else 0))
        E[m] *= 0.4
    OD = np.einsum("ij,jrc->rci", V, np.stack([H.clip(0), E])) + rng.normal(0, 0.01, (h, w, 3))
    return np.clip(np.round(255 * 10 ** (-OD.clip(0)) - 1), 0, 255).astype(np.uint8)


def run(*args, cwd):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return r.stdout


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    rng = np.random.default_rng(11)
    data = tmp_path_factory.mktemp("ws") / "data"
    bh = data / "BreaKHis_v1" / "histology_slides" / "breast"
    types_b, types_m = ["A", "F", "PT", "TA"], ["DC", "LC", "MC", "PC"]
    for i in range(20):
        mal = i >= 8
        lab, typ = ("M", types_m[i % 4]) if mal else ("B", types_b[i % 4])
        pid = f"14-{1000 + i}"
        for mag in (40, 100):
            d = bh / ("malignant" if mal else "benign") / "SOB" / typ / f"SOB_{lab}_{typ}_{pid}" / f"{mag}X"
            d.mkdir(parents=True, exist_ok=True)
            for s in range(1, 5):
                Image.fromarray(tissue(rng, 92, 140, mal)).save(d / f"SOB_{lab}_{typ}-{pid}-{mag}-{s:03d}.png")
    pc = data / "pcam"; pc.mkdir(parents=True)
    for split, n in (("train", 60), ("valid", 30), ("test", 30)):
        y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(np.uint8)
        x = np.stack([tissue(rng, 96, 96, bool(v)) for v in y])
        for part, arr in (("x", x), ("y", y.reshape(n, 1, 1, 1))):
            h5 = pc / f"camelyonpatch_level_2_split_{split}_{part}.h5"
            with h5py.File(h5, "w") as f:
                f.create_dataset(part, data=arr)
            with open(h5, "rb") as fi, gzip.open(str(h5) + ".gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            h5.unlink()
        pd.DataFrame({"wsi": [f"{split}_slide_{i % 5}" for i in range(n)]}).to_csv(pc / f"camelyonpatch_level_2_split_{split}_meta.csv")
    p5out = data.parent / "p5out"
    run("p5_prepare.py", "--data", data, "--out", p5out, "--pcam-train", 40, "--pcam-valid", 20, "--pcam-test", 20, cwd=P5)
    return data, p5out, data.parent / "features", data.parent / "out"


def _cli(stage, ds, ws, *extra):
    data, p5out, feats, out = ws
    return run("p6_run.py", stage, "--dataset", ds, "--data", data, "--p5", p5out, "--features", feats, "--out", out,
               "--grid", "mini", "--jobs", 1, "--n-boot", 200, "--n-per-fold", 8, *extra, cwd=HERE)


def test_fast_features_match_reference():
    rng = np.random.default_rng(0)
    H = stain.rgb_to_od(tissue(rng, 120, 150, True)).mean(axis=2)
    for c in M.default_grid("mini"):
        G = M.gradient(H, c)
        assert np.abs(M.features(G) - M.fm.features(G)).max() < 1e-9
        if M.kernel_for(c) is not None:
            assert np.abs(G - M.fm.grad_mag(H, M.kernel_for(c))).max() < 1e-12


def test_extract_is_resumable(workspace):
    _, _, feats, _ = workspace
    js = lambda txt: json.loads(next(l for l in txt.splitlines() if l.startswith("{")))
    first = js(_cli("extract", "breakhis", workspace, "--chunk", 40, "--max-seconds", 0.01))
    assert first["chunks_done_now"] >= 1
    while True:
        r = js(_cli("extract", "breakhis", workspace, "--chunk", 40))
        if r["chunks_remaining"] == 0:
            break
    assert len(list((feats / "breakhis").glob("chunk_*.npz"))) == 4


def test_breakhis_evaluate_robust_report(workspace):
    _, _, _, out = workspace
    _cli("evaluate", "breakhis", workspace)
    d = out / "breakhis"
    summ = pd.read_csv(d / "summary.csv")
    allb = summ[(summ.block == "all") & (summ.classifier == "svm")].set_index("family")
    assert allb.auc.min() > 0.8, allb.auc                    # the planted signal is found by every family
    preds = pd.read_csv(d / "predictions.csv")
    meta_ok = preds.groupby(["family", "classifier"]).item.nunique().eq(160).all()
    assert meta_ok                                            # every image predicted once per family and classifier
    sel = pd.read_csv(d / "selections.csv")
    assert set(sel.fold) == {0, 1, 2, 3, 4} and len(sel) == 5 * len({c.family for c in M.default_grid("mini")}) * 2
    dec = pd.read_csv(d / "decisions.csv")
    assert dec.primary.sum() == 1 and set(dec.decision) <= {"superior", "non-inferior", "inferior", "inconclusive"}
    assert (d / "holdout_protocol.csv").exists() and (d / "wilcoxon_svm.csv").exists()
    _cli("robust", "breakhis", workspace)
    rob = pd.read_csv(d / "robust_results.csv")
    clean = rob[rob.perturbation == "clean"]
    assert np.allclose(clean.rho, 0) and np.allclose(clean.delta_accuracy, 0)
    fixed = rob[(rob["mode"] == "fixed") & (rob.perturbation == "bright_0.9")].groupby("family").rho.mean()
    assert fixed["plain_gl"] > fixed["proposed2"]             # zero sum removes the brightness offset (T5)
    _cli("report", "breakhis", workspace)
    assert (out / "P6_results.xlsx").exists()
    assert (out / "figures" / "fig_p6_breakhis_auc_blocks.png").exists()


def test_pcam_extract_evaluate(workspace):
    _, _, _, out = workspace
    _cli("extract", "pcam", workspace)
    _cli("evaluate", "pcam", workspace)
    summ = pd.read_csv(out / "pcam" / "summary.csv")
    assert summ[(summ.block == "all")].auc.notna().all()
    assert len(pd.read_csv(out / "pcam" / "decisions.csv")) > 0
