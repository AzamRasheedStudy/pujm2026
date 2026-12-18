"""P6 stage 1: feature extraction for every configuration (resumable, parallel).

Output per dataset: features/<dataset>/chunk_XXXXX.npz with X (n_items, n_configs, 15) and the item ids,
plus configs.json. Rerunning skips finished chunks, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import methods as M

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "05_P5_data"))
import stain as S  # noqa: E402

V_COLS = ["h_r", "h_g", "h_b", "e_r", "e_g", "e_b"]


def v_from_row(r) -> np.ndarray:
    return np.array([[r["h_r"], r["e_r"]], [r["h_g"], r["e_g"]], [r["h_b"], r["e_b"]]], dtype=float)


def channels(I: np.ndarray, V: np.ndarray) -> dict:
    """Hematoxylin channel (negatives kept) and mean-OD 'gray' channel for the no-separation ablation."""
    OD = S.rgb_to_od(I[..., :3])
    H = (np.linalg.pinv(V) @ OD.reshape(-1, 3).T)[0].reshape(OD.shape[:2])
    return {"H": H, "gray": OD.mean(axis=2)}


def item_features(I: np.ndarray, V: np.ndarray, configs: list[M.Config]) -> np.ndarray:
    ch = channels(I, V)
    return np.stack([M.features(M.gradient(ch[c.channel], c)) for c in configs])


# ----------------------------------------------------------------------------- dataset adapters

def breakhis_items(data_root: Path, p5_out: Path) -> pd.DataFrame:
    man = pd.read_csv(p5_out / "breakhis_manifest.csv")
    st = pd.read_csv(p5_out / "breakhis_stain_per_patient.csv")[["patient_id"] + V_COLS]
    folds = pd.read_csv(p5_out / "breakhis_folds.csv")
    df = man.merge(st, on="patient_id").merge(folds.drop(columns=["label", "tumor_type", "n_images"]), on="patient_id")
    df["item_id"] = df["path"]
    df["group"] = df["patient_id"]
    root = data_root
    for cand in (data_root / "BreaKHis_v1", data_root):
        if (cand / df["path"].iloc[0]).exists():
            root = cand
            break
    df["abs_path"] = [str(root / p) for p in df["path"]]
    return df.reset_index(drop=True)


def pcam_items(data_root: Path, p5_out: Path) -> pd.DataFrame:
    sub = pd.read_csv(p5_out / "pcam_subset.csv")
    st = pd.read_csv(p5_out / "pcam_stain_per_slide.csv")
    st = st.dropna(subset=["h_r"])[["split", "wsi"] + V_COLS]
    df = sub.merge(st, on=["split", "wsi"], how="left")
    ref = S.describe(np.c_[S.RUIFROK_H, S.RUIFROK_E])
    for c in V_COLS:                       # slides with too little tissue fall back to the Ruifrok vectors
        df[c] = df[c].fillna(ref[c])
    root = data_root / "pcam" if (data_root / "pcam").exists() else data_root
    df["item_id"] = df["split"] + ":" + df["index"].astype(str)
    df["group"] = df["wsi"]
    df["abs_path"] = str(root)
    return df.reset_index(drop=True)


def _load(df_chunk: pd.DataFrame, dataset: str):
    if dataset == "breakhis":
        for _, r in df_chunk.iterrows():
            with Image.open(r["abs_path"]) as im:
                yield r, np.asarray(im.convert("RGB"))
    else:
        import h5py
        root = Path(df_chunk["abs_path"].iloc[0])
        for split, g in df_chunk.groupby("split", sort=False):
            with h5py.File(root / f"camelyonpatch_level_2_split_{split}_x.h5", "r") as f:
                X = f["x"]
                for _, r in g.iterrows():
                    yield r, X[int(r["index"])]


def _work(args):
    df_chunk, dataset, configs, path = args
    t = time.time()
    rows, ids = [], []
    for r, I in _load(df_chunk, dataset):
        rows.append(item_features(I, v_from_row(r), configs))
        ids.append(r["item_id"])
    np.savez_compressed(path, X=np.stack(rows).astype(np.float32), ids=np.array(ids))
    return path.name, len(ids), time.time() - t


def run(df: pd.DataFrame, dataset: str, configs: list[M.Config], out_dir: Path,
        chunk: int = 100, n_jobs: int | None = None, max_seconds: float | None = None) -> dict:
    """Extract features for all items; resumable. max_seconds stops submitting new chunks after that time."""
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [c.key for c in configs]
    cfg_file = out_dir / "configs.json"
    if cfg_file.exists() and json.loads(cfg_file.read_text()) != keys:
        raise SystemExit(f"{cfg_file} lists a different grid; use a new output folder")
    cfg_file.write_text(json.dumps(keys))
    jobs = []
    for i, s in enumerate(range(0, len(df), chunk)):
        p = out_dir / f"chunk_{i:05d}.npz"
        if not p.exists():
            jobs.append((df.iloc[s:s + chunk], dataset, configs, p))
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    t0, done = time.time(), []
    if n_jobs == 1:
        for j in jobs:
            done.append(_work(j))
            if max_seconds and time.time() - t0 > max_seconds:
                break
    else:
        with ProcessPoolExecutor(n_jobs) as ex:
            for res in ex.map(_work, jobs):
                done.append(res)
    total = -(-len(df) // chunk)
    remaining = total - len(list(out_dir.glob("chunk_*.npz")))
    return dict(chunks_total=total, chunks_done_now=len(done), chunks_remaining=remaining,
                seconds=round(time.time() - t0, 1))


def load(out_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    keys = json.loads((out_dir / "configs.json").read_text())
    parts = [np.load(p) for p in sorted(out_dir.glob("chunk_*.npz"))]
    return np.concatenate([p["X"] for p in parts]), np.concatenate([p["ids"] for p in parts]), keys
