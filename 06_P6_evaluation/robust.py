"""P6 stage 3: robustness to stain and brightness perturbations on real test images.

For each outer fold, a class-balanced sample of test images is perturbed; features are recomputed
with each family's configuration selected in that fold, under two stain pipelines:
  fixed   = the patient's (or slide's) pooled stain matrix, as in the main analysis
  macenko = Macenko re-estimated on each perturbed image (total-OD tissue rule)
Outputs feature drift (raw and standardised) and the change in AUC / accuracy of the fold's model.
"""
from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

import evaluate as E
import extract as X_
import methods as M
import stain as S

PERTURBATIONS = ["clean", "bright_0.8", "bright_0.9", "bright_1.1", "h_int_0.7", "h_int_1.3",
                 "h_vec_10", "e_vec_5", "e_vec_10"]


def _rotate(V, col, deg):
    a, b = V[:, col], V[:, 1 - col]
    bp = b - (b @ a) * a; bp /= np.linalg.norm(bp)
    t = np.deg2rad(deg)
    W = V.copy(); W[:, col] = np.cos(t) * a + np.sin(t) * bp
    return W


def perturb(I: np.ndarray, V: np.ndarray, name: str) -> np.ndarray:
    if name == "clean":
        return I
    kind, val = name.rsplit("_", 1); val = float(val)
    if kind == "bright":                       # OD offset form: (I + 1) -> c (I + 1)
        return np.round(np.clip(val * (I.astype(float) + 1) - 1, 0, 255)).astype(np.uint8)
    OD = S.rgb_to_od(I)
    C = (np.linalg.pinv(V) @ OD.reshape(-1, 3).T).reshape(2, *OD.shape[:2])
    if kind == "h_int":
        OD = OD + (val - 1) * np.einsum("i,rc->rci", V[:, 0], C[0])
    else:
        col = 0 if kind == "h_vec" else 1
        OD = OD + np.einsum("i,rc->rci", _rotate(V, col, val)[:, col] - V[:, col], C[col])
    return np.clip(np.round(255 * 10 ** (-OD.clip(0)) - 1), 0, 255).astype(np.uint8)


def _fold_job(args):
    k, items, dataset, cfgs = args
    rows = []
    for r, I in X_._load(items, dataset):
        V = X_.v_from_row(r)
        for pert in PERTURBATIONS:
            Ip = perturb(I, V, pert)
            for mode in ("fixed", "macenko"):
                if mode == "fixed":
                    Vm = V
                else:
                    try:
                        Vm = S.macenko_from_od(S.tissue_od_sample(Ip, 20000, np.random.default_rng(0)))
                    except ValueError:
                        Vm = V
                ch = X_.channels(Ip, Vm)
                for fam, c in cfgs.items():
                    phi = M.features(M.gradient(ch[c.channel], c))
                    rows.append(dict(fold=k, item_id=r["item_id"], y=int(r["y"]), perturbation=pert, mode=mode,
                                     family=fam, **{f"f{i}": v for i, v in enumerate(phi)}))
    return pd.DataFrame(rows)


def parse_key(key: str) -> M.Config:
    m, a, l, K, ch = key.split("|")
    return M.Config(m, float(a[2:]), float(l[2:]), int(K[2:]), ch)


def run(df: pd.DataFrame, dataset: str, selections: pd.DataFrame, n_per_fold: int = 80, seed: int = 2026,
        classifier: str = "svm", n_jobs: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    jobs = []
    for k in sorted(df.fold.unique()):
        te = df[df.fold == k]
        pick = pd.concat([g.sample(min(len(g), n_per_fold // 2), random_state=int(rng.integers(1e9))) for _, g in te.groupby("y")])
        sel = selections[(selections.fold == k) & (selections.classifier == classifier)]
        cfgs = {r.family: parse_key(r.config) for r in sel.itertuples()}
        jobs.append((k, pick, dataset, cfgs))
    if n_jobs == 1:
        parts = [_fold_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(n_jobs) as ex:
            parts = list(ex.map(_fold_job, jobs))
    return pd.concat(parts, ignore_index=True)


def analyse(feat: pd.DataFrame, Xall: np.ndarray, keys: list[str], df: pd.DataFrame,
            selections: pd.DataFrame, classifier: str = "svm", seed: int = 2026) -> pd.DataFrame:
    """Drift and performance change per (family, perturbation, mode), pooled over folds."""
    fcols = [c for c in feat.columns if c.startswith("f") and c[1:].isdigit()]
    out = []
    key_idx = {k: i for i, k in enumerate(keys)}
    for (k, fam), g in feat.groupby(["fold", "family"]):
        s = selections[(selections.fold == k) & (selections.family == fam) & (selections.classifier == classifier)].iloc[0]
        ci = key_idx[s.config]
        tr = np.flatnonzero(df.fold.values != k)
        model = E._pipe(classifier, seed).set_params(**ast.literal_eval(s.hyperparameters)).fit(Xall[tr, ci], df.y.values[tr])
        sd = Xall[tr, ci].std(axis=0) + 1e-12
        for mode, gm in g.groupby("mode"):
            clean = gm[gm.perturbation == "clean"].set_index("item_id")[fcols]
            for pert, gp in gm.groupby("perturbation"):
                P = gp.set_index("item_id").loc[clean.index]
                A, B = clean.values, P[fcols].values
                rho = np.linalg.norm(B - A, axis=1) / np.linalg.norm(A, axis=1)
                rho_std = np.linalg.norm((B - A) / sd, axis=1) / np.sqrt(len(fcols))
                y = P.y.values
                sc = E._score(model, B); pr = model.predict(B)
                out.append(dict(fold=k, family=fam, mode=mode, perturbation=pert, n=len(y),
                                rho=rho.mean(), rho_std=rho_std.mean(),
                                auc=roc_auc_score(y, sc) if len(set(y)) == 2 else np.nan,
                                accuracy=accuracy_score(y, pr)))
    res = pd.DataFrame(out)
    base = res[res.perturbation == "clean"].set_index(["fold", "family", "mode"])[["auc", "accuracy"]]
    res = res.join(base, on=["fold", "family", "mode"], rsuffix="_clean")
    res["delta_auc"] = res.auc - res.auc_clean
    res["delta_accuracy"] = res.accuracy - res.accuracy_clean
    return res
