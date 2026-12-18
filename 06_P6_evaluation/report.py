"""P6 stage 4: results workbook and grayscale figures from whatever stages have finished."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

LABEL = {"proposed2": "Proposed (two-sided)", "proposed1": "Proposed (one-sided)", "proposed2_gray": "Proposed, no stain sep.",
         "backward": "Backward diff. (λ = 0)", "sobel": "Sobel", "gabor": "Gabor", "plain_gl": "Plain GL",
         "centre_gl": "Centre-projected GL", "cf": "Caputo–Fabrizio"}
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8.5, "savefig.dpi": 300})


def _read(p: Path):
    return pd.read_csv(p) if p.exists() else None


def fig_blocks(summary: pd.DataFrame, path: Path):
    s = summary[(summary.classifier == "svm") & summary.block.str.match(r"^fold\d+_mag\d+$")]
    if s.empty:
        s = summary[(summary.classifier == "svm") & summary.block.str.match(r"^fold\d+$")]
    tab = s.pivot(index="block", columns="family", values="auc")
    order = tab.rank(axis=1, ascending=False).mean().sort_values().index
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    bp = ax.boxplot([tab[c].dropna() for c in order], patch_artist=True, widths=0.6, medianprops=dict(color="k"))
    for b, c in zip(bp["boxes"], order):
        b.set_facecolor("0.45" if c == "proposed2" else "0.88"); b.set_edgecolor("k")
    ax.set_xticks(range(1, len(order) + 1), [LABEL.get(c, c) for c in order], rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("AUC per fold × magnification block")
    ax.set_title("BreakHis, SVM-RBF, nested patient-wise CV (families ordered by mean rank)", fontsize=8.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_sensitivity(sel: pd.DataFrame, path: Path):
    rows = []
    for r in sel[(sel.family == "proposed2") & (sel.classifier == "svm")].itertuples():
        for item in r.config_inner_auc.split(";"):
            key, auc = item.rsplit("=", 1)
            m, a, l, K, ch = key.split("|")
            rows.append(dict(alpha=float(a[2:]), lam=float(l[2:]), K=int(K[2:]), auc=float(auc), fold=r.fold))
    if not rows:
        return
    d = pd.DataFrame(rows).groupby(["alpha", "lam", "K"]).auc.mean().reset_index()
    Ks = sorted(d.K.unique())
    fig, ax = plt.subplots(1, len(Ks), figsize=(max(5.0, 2.4 * len(Ks)), 2.6), squeeze=False)
    vmin, vmax = d.auc.min(), d.auc.max()
    for a_, K in zip(ax[0], Ks):
        t = d[d.K == K].pivot(index="lam", columns="alpha", values="auc")
        im = a_.imshow(t.values, cmap="gray_r", vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
        a_.set_xticks(range(t.shape[1]), [f"{v:g}" for v in t.columns], fontsize=6.5)
        a_.set_yticks(range(t.shape[0]), [f"{v:g}" for v in t.index], fontsize=7)
        a_.set_xlabel("α"); a_.set_title(f"K = {K}", fontsize=8)
    ax[0, 0].set_ylabel("λ")
    fig.colorbar(im, ax=ax[0, -1], fraction=0.05, label="inner-CV AUC")
    fig.suptitle("Inner-CV AUC of the proposed mask by (α, λ, K), mean over outer folds", fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_robust(res: pd.DataFrame, path: Path):
    """Heatmaps of the mean change in accuracy (families x perturbations), one per stain pipeline."""
    order = ["bright_0.8", "bright_0.9", "bright_1.1", "h_int_0.7", "h_int_1.3", "h_vec_10", "e_vec_5", "e_vec_10"]
    names = ["Bright.\n×0.8", "Bright.\n×0.9", "Bright.\n×1.1", "H int.\n×0.7", "H int.\n×1.3",
             "H-vec.\n10°", "E-vec.\n5°", "E-vec.\n10°"]
    r = res[res.perturbation != "clean"].groupby(["mode", "family", "perturbation"]).delta_accuracy.mean()
    fams = [f for f in LABEL if f in set(res.family)]
    cols = [p for p in order if p in set(res.perturbation)]
    lim = max(0.01, float(np.nanmax(np.abs(r.values))))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 0.45 * len(fams) + 1.3), sharey=True)
    for a_, mode in zip(ax, ("fixed", "macenko")):
        M_ = np.array([[r.get((mode, f, p), np.nan) for p in cols] for f in fams])
        a_.imshow(-M_, cmap="Greys", vmin=0, vmax=lim, aspect="auto")
        for i in range(len(fams)):
            for j in range(len(cols)):
                v = M_[i, j]
                if v == v:
                    a_.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.5,
                            color="white" if -v > 0.6 * lim else "black")
        a_.set_xticks(range(len(cols)), [names[order.index(p)] for p in cols], fontsize=6.5)
        a_.set_title("Stain matrix fixed per patient" if mode == "fixed" else "Macenko re-estimated per image", fontsize=8.5)
    ax[0].set_yticks(range(len(fams)), [LABEL[f] for f in fams], fontsize=7)
    fig.suptitle("Change in accuracy under perturbation (darker = larger loss)", fontsize=8.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _style(xlsx: Path):
    wb = load_workbook(xlsx)
    thin = Side(style="thin", color="999999")
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                c.font = Font(name="Arial", size=10, bold=c.row == 1, color="FFFFFF" if c.row == 1 else "000000")
                if c.row == 1:
                    c.fill = PatternFill("solid", fgColor="404040"); c.alignment = Alignment(wrap_text=True)
                c.border = Border(left=thin, right=thin, top=thin, bottom=thin)
        for j, col in enumerate(ws.columns, start=1):
            wdt = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[get_column_letter(j)].width = min(max(10, wdt + 2), 90 if ws.title == "README" else 40)
        ws.freeze_panes = "A2"
    wb.save(xlsx)


def build(out: Path):
    figs = out / "figures"; figs.mkdir(parents=True, exist_ok=True)
    sheets = {"README": pd.DataFrame({"P6 results (PUJM-Research 2026)": [
        "Generated by report.py from outputs/<dataset>/. Primary endpoint: BreakHis image-level AUC, SVM-RBF, "
        "nested patient-wise 5-fold CV, proposed two-sided mask vs Sobel (decision rule: P6 analysis plan).",
        "Decisions: superior = bootstrap 95% CI of delta-AUC above 0 and Holm-corrected Wilcoxon p < 0.05; "
        "non-inferior = CI lower bound above -0.01; inferior = CI upper bound below 0; otherwise inconclusive."]})}
    for ds in ("breakhis", "pcam"):
        d = out / ds
        summ, dec, sel = _read(d / "summary.csv"), _read(d / "decisions.csv"), _read(d / "selections.csv")
        if summ is None:
            continue
        tag = "BH" if ds == "breakhis" else "PCam"
        if dec is not None:
            sheets[f"{tag} decisions"] = dec.round(4)
        sheets[f"{tag} summary"] = summ[summ.block == "all"].round(4)
        mag = summ[summ.block.str.match(r"^mag\d+$")]
        if len(mag):
            sheets[f"{tag} by magnification"] = mag.round(4)
        for clf in ("svm", "rf"):
            w = _read(d / f"wilcoxon_{clf}.csv")
            if w is not None:
                sheets[f"{tag} Wilcoxon {clf}"] = w.round(5)
        if (d / "tests.json").exists():
            t = json.loads((d / "tests.json").read_text())
            sheets[f"{tag} Friedman"] = pd.DataFrame([dict(classifier=k, blocks=v["blocks"], statistic=v["friedman_stat"],
                                                           p=v["friedman_p"], mean_ranks=json.dumps(v["mean_ranks"]))
                                                      for k, v in t.items()])
        if sel is not None:
            sheets[f"{tag} selections"] = sel.drop(columns=["config_inner_auc"])
        ho = _read(d / "holdout_protocol.csv")
        if ho is not None:
            sheets[f"{tag} holdout protocol"] = (ho.groupby(["family", "block"])[["auc", "accuracy", "patient_recognition_rate"]]
                                                 .agg(["mean", "std"]).round(4).reset_index())
            sheets[f"{tag} holdout protocol"].columns = [" ".join(c).strip() for c in sheets[f"{tag} holdout protocol"].columns]
        rob = _read(d / "robust_results.csv")
        if rob is not None:
            sheets[f"{tag} robustness"] = (rob.groupby(["mode", "perturbation", "family"])[["rho", "rho_std", "delta_auc", "delta_accuracy"]]
                                           .mean().round(4).reset_index())
            fig_robust(rob, figs / f"fig_p6_{ds}_robustness.png")
        fig_blocks(summ, figs / f"fig_p6_{ds}_auc_blocks.png") if ds == "breakhis" else None
        if sel is not None:
            fig_sensitivity(sel, figs / f"fig_p6_{ds}_sensitivity.png")
    xlsx = out / "P6_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    _style(xlsx)
    print("report written:", xlsx, sorted(p.name for p in figs.iterdir()))
