"""P6 stage 2: nested cross-validation, metrics and statistics.

For each method family, the mask configuration and the classifier hyper-parameters are chosen
inside the training folds only (inner patient-grouped CV), then the outer test fold is predicted once.
"""
from __future__ import annotations

import warnings
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)

CLASSIFIERS = {
    "svm": (lambda seed: SVC(kernel="rbf", probability=False, random_state=seed),
            {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]}),
    "rf": (lambda seed: RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=seed),
           {"randomforestclassifier__max_features": ["sqrt", 0.5],
            "randomforestclassifier__min_samples_leaf": [1, 5]}),
}


def _pipe(clf: str, seed: int):
    return make_pipeline(StandardScaler(), CLASSIFIERS[clf][0](seed))


def _score(model, X):
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]


def _inner_auc(X, y, g, model, splits) -> float:
    aucs = []
    for tr, va in splits:
        m = clone(model).fit(X[tr], y[tr])
        if len(np.unique(y[va])) == 2:
            aucs.append(roc_auc_score(y[va], _score(m, X[va])))
    return float(np.mean(aucs)) if aucs else np.nan


def families(keys: list[str]) -> dict[str, list[int]]:
    fam = {}
    for i, k in enumerate(keys):
        method, *_, channel = k.split("|")
        fam.setdefault(method + ("" if channel == "H" else "_gray"), []).append(i)
    return fam


def _fold_job(args):
    k, X, y, groups, outer, keys, classifiers, inner_k, seed, fams = args
    F = families(keys)
    tr, te = np.flatnonzero(outer != k), np.flatnonzero(outer == k)
    sgkf = StratifiedGroupKFold(inner_k, shuffle=True, random_state=seed + int(k))
    splits = list(sgkf.split(tr, y[tr], groups[tr]))
    preds, sel = [], []
    for fam, clf in product(fams, classifiers):
        base = _pipe(clf, seed)
        cfg_auc = {ci: _inner_auc(X[tr, ci], y[tr], groups[tr], base, splits) for ci in F[fam]}
        best_ci = max(cfg_auc, key=lambda c: (np.nan_to_num(cfg_auc[c], nan=-1), -c))
        grid = CLASSIFIERS[clf][1]
        best_hp, best_auc = {}, -1.0
        for vals in product(*grid.values()):
            hp = dict(zip(grid, vals))
            a = _inner_auc(X[tr, best_ci], y[tr], groups[tr], clone(base).set_params(**hp), splits)
            if a > best_auc:
                best_hp, best_auc = hp, a
        model = clone(base).set_params(**best_hp).fit(X[tr, best_ci], y[tr])
        preds.append(pd.DataFrame({"fold": k, "family": fam, "classifier": clf, "item": te,
                                   "score": _score(model, X[te, best_ci]),
                                   "pred": model.predict(X[te, best_ci]).astype(int), "y": y[te]}))
        sel.append(dict(fold=int(k), family=fam, classifier=clf, config=keys[best_ci], inner_auc=best_auc,
                        hyperparameters=str(best_hp),
                        config_inner_auc=";".join(f"{keys[c]}={a:.4f}" for c, a in cfg_auc.items())))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(sel)


def nested_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, outer: np.ndarray, keys: list[str],
              classifiers=("svm", "rf"), inner_k: int = 3, seed: int = 2026, fams: list[str] | None = None,
              test_folds=None, n_jobs: int = 1):
    """Returns (predictions, selections). X: (n, n_configs, 15); outer: outer-fold id per item.
    Configuration and hyper-parameters are chosen by inner patient-grouped CV on the training part only."""
    fams = fams or list(families(keys))
    folds = sorted(np.unique(outer)) if test_folds is None else list(test_folds)
    jobs = [(k, X, y, groups, outer, keys, classifiers, inner_k, seed, fams) for k in folds]
    if n_jobs == 1:
        res = [_fold_job(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(n_jobs) as ex:
            res = list(ex.map(_fold_job, jobs))
    return pd.concat([r[0] for r in res], ignore_index=True), pd.concat([r[1] for r in res], ignore_index=True)


def holdout_eval(X: np.ndarray, y: np.ndarray, split: np.ndarray, keys: list[str], classifiers=("svm", "rf"),
                 seed: int = 2026, fams: list[str] | None = None):
    """Predefined train / valid / test (PCam): choose configuration and hyper-parameters on valid, test once."""
    F = families(keys)
    fams = fams or list(F)
    tr, va, te = (np.flatnonzero(split == s) for s in ("train", "valid", "test"))
    preds, sel = [], []
    for fam, clf in product(fams, classifiers):
        base = _pipe(clf, seed)
        def val_auc(ci, model):
            m = clone(model).fit(X[tr, ci], y[tr])
            return roc_auc_score(y[va], _score(m, X[va, ci]))
        cfg_auc = {ci: val_auc(ci, base) for ci in F[fam]}
        best_ci = max(cfg_auc, key=lambda c: (cfg_auc[c], -c))
        grid = CLASSIFIERS[clf][1]
        best_hp, best_auc = {}, -1.0
        for vals in product(*grid.values()):
            hp = dict(zip(grid, vals))
            a = val_auc(best_ci, clone(base).set_params(**hp))
            if a > best_auc:
                best_hp, best_auc = hp, a
        model = clone(base).set_params(**best_hp).fit(X[tr, best_ci], y[tr])
        preds.append(pd.DataFrame({"fold": 0, "family": fam, "classifier": clf, "item": te,
                                   "score": _score(model, X[te, best_ci]),
                                   "pred": model.predict(X[te, best_ci]).astype(int), "y": y[te]}))
        sel.append(dict(fold=0, family=fam, classifier=clf, config=keys[best_ci], inner_auc=best_auc,
                        hyperparameters=str(best_hp),
                        config_inner_auc=";".join(f"{keys[c]}={a:.4f}" for c, a in cfg_auc.items())))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(sel)


def metrics(df: pd.DataFrame) -> dict:
    y, s, p = df.y.values, df.score.values, df.pred.values
    out = dict(n=len(df), auc=roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan,
               accuracy=accuracy_score(y, p), balanced_accuracy=balanced_accuracy_score(y, p),
               f1=f1_score(y, p, zero_division=0), mcc=matthews_corrcoef(y, p) if len(np.unique(p)) > 1 else 0.0)
    if "group" in df:
        g = df.assign(correct=(df.y == df.pred)).groupby("group")
        out["patient_recognition_rate"] = g.correct.mean().mean()          # Spanhol et al. (2016)
        pt = g.agg(y=("y", "first"), s=("score", "mean"))
        out["patient_auc"] = roc_auc_score(pt.y, pt.s) if pt.y.nunique() == 2 else np.nan
    return out


def summarise(preds: pd.DataFrame, meta: pd.DataFrame, by_mag: bool = True) -> pd.DataFrame:
    d = preds.merge(meta[["group"] + (["magnification"] if by_mag and "magnification" in meta else [])],
                    left_on="item", right_index=True)
    rows = []
    for (fam, clf), g in d.groupby(["family", "classifier"]):
        rows.append(dict(family=fam, classifier=clf, block="all", **metrics(g)))
        for k, gk in g.groupby("fold"):
            rows.append(dict(family=fam, classifier=clf, block=f"fold{k}", **metrics(gk)))
        if "magnification" in d:
            for (k, mg), gm in g.groupby(["fold", "magnification"]):
                rows.append(dict(family=fam, classifier=clf, block=f"fold{k}_mag{mg}", **metrics(gm)))
            for mg, gm in g.groupby("magnification"):
                rows.append(dict(family=fam, classifier=clf, block=f"mag{mg}", **metrics(gm)))
    return pd.DataFrame(rows)


def block_tests(summary: pd.DataFrame, reference: str = "proposed2", classifier: str = "svm",
                metric: str = "auc", pattern: str = r"^fold\d+_mag\d+$") -> tuple[dict, pd.DataFrame]:
    """Friedman test over blocks, then Wilcoxon signed-rank of `reference` vs each other family (Holm)."""
    s = summary[(summary.classifier == classifier) & summary.block.str.match(pattern)]
    if s.empty:
        s = summary[(summary.classifier == classifier) & summary.block.str.match(r"^fold\d+$")]
    tab = s.pivot(index="block", columns="family", values=metric).dropna(axis=1)
    fr = stats.friedmanchisquare(*[tab[c] for c in tab]) if tab.shape[1] >= 3 else None
    ranks = tab.rank(axis=1, ascending=False).mean().sort_values()
    rows = []
    for fam in tab.columns.drop(reference, errors="ignore"):
        d = tab[reference] - tab[fam]
        p = stats.wilcoxon(d, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
        rows.append(dict(family=fam, mean_diff=d.mean(), median_diff=d.median(), wins=int((d > 0).sum()),
                         losses=int((d < 0).sum()), p=p))
    w = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(w)
    w["p_holm"] = np.minimum(1, np.maximum.accumulate(w.p * (m - np.arange(m)))) if m else []
    info = dict(blocks=len(tab), families=list(tab.columns), friedman_stat=None if fr is None else fr.statistic,
                friedman_p=None if fr is None else fr.pvalue, mean_ranks=ranks.round(3).to_dict())
    return info, w


def paired_bootstrap(preds: pd.DataFrame, meta: pd.DataFrame, a: str, b: str, classifier: str = "svm",
                     n_boot: int = 2000, seed: int = 2026) -> dict:
    """95 % CI of AUC(a) - AUC(b), resampling groups (patients or slides) within each class."""
    rng = np.random.default_rng(seed)
    d = preds[preds.classifier == classifier].merge(meta[["group"]], left_on="item", right_index=True)
    A = d[d.family == a].set_index("item")
    B = d[d.family == b].set_index("item").loc[A.index]
    grp = A.group.values
    lab = pd.Series(A.y.values).groupby(grp)
    idx_of = {g_: np.flatnonzero(grp == g_) for g_ in lab.groups}
    if lab.nunique().max() == 1:          # one class per group (BreakHis patients): stratify by class
        cls = lab.first()
        by_class = {c: cls.index[cls.values == c].values for c in (0, 1)}
    else:                                 # mixed groups (PCam slides): plain group bootstrap
        by_class = {0: np.array(list(idx_of)), 1: np.array([], dtype=object)}
    obs = roc_auc_score(A.y, A.score) - roc_auc_score(B.y, B.score)
    diffs = []
    for _ in range(n_boot):
        gs = np.concatenate([rng.choice(by_class[c], len(by_class[c]), replace=True) for c in (0, 1) if len(by_class[c])])
        ii = np.concatenate([idx_of[g_] for g_ in gs])
        diffs.append(roc_auc_score(A.y.values[ii], A.score.values[ii]) - roc_auc_score(B.y.values[ii], B.score.values[ii]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(a=a, b=b, classifier=classifier, delta_auc=obs, ci_low=lo, ci_high=hi, n_boot=n_boot)


def decision(boot: dict, wil_p_holm: float, margin: float = 0.01) -> str:
    """Pre-registered decision rule (P6 plan, Section 5)."""
    if boot["ci_low"] > 0 and wil_p_holm < 0.05:
        return "superior"
    if boot["ci_low"] > -margin:
        return "non-inferior"
    if boot["ci_high"] < 0:
        return "inferior"
    return "inconclusive"
