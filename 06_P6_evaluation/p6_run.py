"""P6 evaluation runner (PUJM-Research 2026).

Stages (run from the 06_P6_evaluation folder):
  python p6_run.py extract  --dataset breakhis --data ..\\data      features for every configuration (resumable)
  python p6_run.py evaluate --dataset breakhis                     nested CV, metrics, tests, bootstrap, decisions
  python p6_run.py robust   --dataset breakhis --data ..\\data      perturbation experiment on test images
  python p6_run.py report                                          workbook and figures from whatever has finished
  python p6_run.py all      --dataset breakhis --data ..\\data      all of the above
Use --jobs N to set the number of processes (default: CPU count minus one).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as E
import extract as X_
import methods as M

HERE = Path(__file__).resolve().parent
PRIMARY = dict(reference="proposed2", classifier="svm", comparator="sobel", metric="auc", margin=0.01)


def items(dataset: str, data: Path, p5: Path) -> pd.DataFrame:
    return X_.breakhis_items(data, p5) if dataset == "breakhis" else X_.pcam_items(data, p5)


def aligned(df: pd.DataFrame, feat_dir: Path):
    X, ids, keys = X_.load(feat_dir)
    pos = pd.Series(np.arange(len(ids)), index=ids)
    missing = set(df.item_id) - set(ids)
    if missing:
        raise SystemExit(f"{len(missing)} items have no features yet; finish the extract stage first")
    return X[pos.loc[df.item_id].values], keys


def stage_extract(a, df):
    grid = M.default_grid(a.grid or ("full" if a.dataset == "breakhis" else "core"))
    res = X_.run(df, a.dataset, grid, a.features / a.dataset, chunk=a.chunk, n_jobs=a.jobs, max_seconds=a.max_seconds)
    print(json.dumps(res))
    return res


def stage_evaluate(a, df):
    out = a.out / a.dataset; out.mkdir(parents=True, exist_ok=True)
    X, keys = aligned(df, a.features / a.dataset)
    y, groups = df.y.values.astype(int), df.group.values
    t = time.time()
    if a.dataset == "breakhis":
        preds, sel = E.nested_cv(X, y, groups, df.fold.values, keys, n_jobs=a.jobs)
        meta = df[["group", "magnification"]]
    else:
        preds, sel = E.holdout_eval(X, y, df.split.values, keys)
        meta = df[["group"]]
    preds.to_csv(out / "predictions.csv", index=False)
    sel.to_csv(out / "selections.csv", index=False)
    summ = E.summarise(preds, meta)
    summ.to_csv(out / "summary.csv", index=False)
    tests, decisions = {}, []
    for clf in ("svm", "rf"):
        if a.dataset == "breakhis":
            info, wil = E.block_tests(summ, PRIMARY["reference"], clf, PRIMARY["metric"])
            wil.to_csv(out / f"wilcoxon_{clf}.csv", index=False)
            tests[clf] = info
        else:
            wil = pd.DataFrame(columns=["family", "p_holm"])
        for fam in sorted(set(preds.family) - {PRIMARY["reference"]}):
            b = E.paired_bootstrap(preds, meta, PRIMARY["reference"], fam, clf, n_boot=a.n_boot)
            p = wil.set_index("family").p_holm.get(fam, np.nan) if len(wil) else np.nan
            b["p_holm"] = p
            b["decision"] = E.decision(b, p if p == p else 1.0, PRIMARY["margin"])
            b["primary"] = (clf == PRIMARY["classifier"] and fam == PRIMARY["comparator"] and a.dataset == "breakhis")
            decisions.append(b)
    pd.DataFrame(decisions).to_csv(out / "decisions.csv", index=False)
    (out / "tests.json").write_text(json.dumps(tests, indent=2, default=float))
    if a.dataset == "breakhis" and a.protocol in ("holdout", "both"):
        rows = []
        for r in range(1, 6):
            outer = (df[f"holdout_{r}"] == "test").astype(int).values
            p_r, _ = E.nested_cv(X, y, groups, outer, keys, classifiers=("svm",), test_folds=[1], n_jobs=1)
            s_r = E.summarise(p_r.assign(fold=r), meta)
            rows.append(s_r[s_r.block.isin(["all", "mag40", "mag100", "mag200", "mag400"])].assign(repetition=r))
        pd.concat(rows).to_csv(out / "holdout_protocol.csv", index=False)
    print(json.dumps(dict(stage="evaluate", dataset=a.dataset, seconds=round(time.time() - t, 1))))


def stage_robust(a, df):
    import robust as R
    out = a.out / a.dataset
    sel = pd.read_csv(out / "selections.csv")
    X, keys = aligned(df, a.features / a.dataset)
    if a.dataset == "pcam":
        raise SystemExit("the robustness stage is defined for BreakHis (outer folds); PCam is not perturbed")
    feat = R.run(df, a.dataset, sel, n_per_fold=a.n_per_fold, n_jobs=a.jobs)
    feat.to_csv(out / "robust_features.csv", index=False)
    res = R.analyse(feat, X, keys, df, sel)
    res.to_csv(out / "robust_results.csv", index=False)
    print(json.dumps(dict(stage="robust", rows=len(res))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "evaluate", "robust", "report", "all"])
    ap.add_argument("--dataset", choices=["breakhis", "pcam"], default="breakhis")
    ap.add_argument("--data", type=Path, default=HERE.parent / "data")
    ap.add_argument("--p5", type=Path, default=HERE.parent / "05_P5_data" / "outputs")
    ap.add_argument("--features", type=Path, default=HERE / "features")
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    ap.add_argument("--grid", choices=["full", "core", "mini"])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-per-fold", type=int, default=80)
    ap.add_argument("--protocol", choices=["cv", "holdout", "both"], default="both")
    a = ap.parse_args()
    if a.stage == "report":
        import report
        report.build(a.out)
        return
    df = items(a.dataset, a.data, a.p5)
    if a.stage in ("extract", "all"):
        r = stage_extract(a, df)
        if r["chunks_remaining"]:
            print("extraction not finished; rerun the same command to resume")
            return
    if a.stage in ("evaluate", "all"):
        stage_evaluate(a, df)
    if a.stage in ("robust", "all") and a.dataset == "breakhis":
        stage_robust(a, df)
    if a.stage == "all":
        import report
        report.build(a.out)


if __name__ == "__main__":
    main()
