"""P4 step 1: constants over the parameter grid and the alpha-grid step (T1-T3)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fracmask as fm

OUT = Path("results"); OUT.mkdir(exist_ok=True)
ALPHAS = np.round(np.arange(0.1, 0.91, 0.1), 2)
LAMS = [0.0, 0.5, 1.0, 1.5, 2.0]
KS = [2, 3, 4, 5]
A_LO, A_HI = 0.1, 0.9
FINE = np.linspace(A_LO, A_HI, 801)

sob_x = fm.Kernel(np.array([1.0, -1.0]) / 2, np.array([-1, 1]), "central")  # Sobel x-part up to smoothing

rows = []
for K in KS:
    for lam in LAMS:
        for a in ALPHAS:
            w = fm.mask(a, lam, K)
            ker = fm.left_kernel(w)
            two = fm.two_sided_kernel(w)
            rows.append(dict(K=K, lam=lam, alpha=a, kappa=fm.kappa_khalil(a, K),
                             w_sum=w.sum(), l1=ker.l1, l1_closed=2 * (fm.kappa_khalil(a, K) + lam),
                             l2=ker.l2, freq_sup=ker.freq_sup(), ratio_sup_l1=ker.freq_sup() / ker.l1,
                             l1_two_sided=two.l1, l2_two_sided=two.l2,
                             dw_l1=np.abs(fm.dmask_dalpha(a, lam, K)).sum()))
grid = pd.DataFrame(rows)
grid.to_csv(OUT / "constants_grid.csv", index=False)

lam_rows = []
for K in KS:
    for lam in LAMS:
        dws = np.array([np.abs(fm.dmask_dalpha(a, lam, K)).sum() for a in FINE])
        l1s = np.array([np.abs(fm.mask(a, lam, K)).sum() for a in FINE])
        mu = np.array([np.abs(np.r_[fm.dgl_dalpha(a, K)[:K], -fm.dgl_dalpha(a, K)[:K].sum()]).sum() for a in FINE])
        Lam = dws.max()
        rel_rate = (dws / l1s).max()           # local relative rate ||dw/da||_1 / ||w||_1
        # shape rate: change of the normalised mask w/||w||_1 (what scale-invariant features see)
        e = 1e-6
        shape = np.array([np.abs(fm.mask(a + e, lam, K) / np.abs(fm.mask(a + e, lam, K)).sum()
                                 - fm.mask(a - e, lam, K) / np.abs(fm.mask(a - e, lam, K)).sum()).sum() / (2 * e)
                          for a in FINE[1:-1]])
        lam_rows.append(dict(K=K, lam=lam, Lambda_K=Lam, mu_K=mu.max(), min_l1=l1s.min(),
                             rel_rate_max=rel_rate, shape_rate_max=shape.max(),
                             step_rel_10pct=0.10 / rel_rate,
                             step_shape_10pct=(0.10 / shape.max()) if shape.max() > 1e-9 else np.inf))
lam_df = pd.DataFrame(lam_rows)
lam_df.to_csv(OUT / "lambda_K.csv", index=False)

# empirical check of T3 on the grid: worst ratio ||w_a - w_b||_1 / (Lambda |a-b|)
rng = np.random.default_rng(3)
worst = 0.0
for r in lam_rows:
    for _ in range(200):
        a, b = rng.uniform(A_LO, A_HI, 2)
        d = np.abs(fm.mask(a, r["lam"], r["K"]) - fm.mask(b, r["lam"], r["K"])).sum()
        worst = max(worst, d / (r["Lambda_K"] * abs(a - b)))

pos = lam_df[lam_df.lam > 0]
step_shape_min = float(pos.step_shape_10pct.min())
summary = dict(
    zero_sum_max=float(grid.w_sum.abs().max()),
    l1_closed_form_max_err=float((grid.l1 - grid.l1_closed).abs().max()),
    sup_over_l1_min=float(grid.ratio_sup_l1.min()), sup_over_l1_max=float(grid.ratio_sup_l1.max()),
    two_sided_l1_over_l1=float((grid.l1_two_sided / grid.l1).max()),
    T3_worst_ratio=float(worst),
    lambda0_shape_rate_max=float(lam_df[lam_df.lam == 0].shape_rate_max.max()),
    step_rel_min=float(lam_df.step_rel_10pct.min()),
    step_shape_min_lam_pos=step_shape_min,
    alpha_step_chosen=float(np.floor(min(step_shape_min, lam_df.step_rel_10pct.min()) / 0.05) * 0.05),
)
(OUT / "constants_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print(lam_df.round(3).to_string())
