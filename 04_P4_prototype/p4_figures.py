"""P4 step 3: grayscale figures (candidate paper figures)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr
from skimage import data as skdata

import fracmask as fm

FIG = Path("figures"); FIG.mkdir(exist_ok=True)
RES = Path("results")
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.linewidth": 0.8,
                     "savefig.dpi": 300, "figure.dpi": 110})
STYLES = [dict(color="0.0", ls="-"), dict(color="0.35", ls="--"), dict(color="0.6", ls="-."), dict(color="0.0", ls=":")]

# ---------------- Figure 1: mask weights and normalised frequency response
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
K, lam = 5, 1.0
for st, a in zip(STYLES, (0.2, 0.5, 0.8)):
    w = fm.mask(a, lam, K)
    ax[0].plot(np.arange(K + 1), w / np.abs(w).sum(), marker="o", ms=3.5, label=f"α = {a}", **st)
    om = np.linspace(0, np.pi, 400)
    resp = np.abs((w[None, :] * np.exp(-1j * om[:, None] * np.arange(K + 1)[None, :])).sum(1))
    ax[1].plot(om, resp / np.abs(w).sum(), label=f"α = {a}", **st)
wb = fm.mask(0.5, 0.0, K)
om = np.linspace(0, np.pi, 400)
ax[1].plot(om, np.abs(1 - np.exp(-1j * om)) / 2, label="λ = 0 (backward diff.)", **STYLES[3])
ax[0].axhline(0, color="0.7", lw=0.6)
ax[0].set(xlabel="k", ylabel="w_k / ‖w‖₁", title="(a) Normalised mask weights (K = 5, λ = 1)")
ax[1].set(xlabel="ω", ylabel="|ŵ(ω)| / ‖w‖₁", title="(b) Normalised frequency response", xlim=(0, np.pi))
for a_ in ax:
    a_.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(FIG / "fig1_mask_and_response.png"); plt.close(fig)

# ---------------- Figure 2: edge response and shift
x = np.arange(40, 88, dtype=float)
xx = np.arange(128.0)
f = ndtr((xx - 63.5) / 1.0)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
curves = [("Backward difference (λ = 0)", fm.left_kernel(fm.mask(0.5, 0.0, 3))),
          ("Proposed one-sided (λ = 2)", fm.left_kernel(fm.mask(0.5, 2.0, 3))),
          ("Proposed two-sided (λ = 2)", fm.two_sided_kernel(fm.mask(0.5, 2.0, 3)))]
for st, (nm, ker) in zip(STYLES, curves):
    r = np.abs(fm.apply_kernel(f[None, :], ker, 1)[0])
    ax[0].plot(xx[40:88], r[40:88] / r.max(), label=nm, **st)
ax[0].axvline(63.5, color="0.5", lw=0.8, ls=":")
ax[0].set(xlim=(55, 75), ylim=(0, 1.35), xlabel="pixel", ylabel="normalised |response|", title="(a) Response to a blurred edge (σ = 1 px)")
ax[0].legend(frameon=False, fontsize=6.5, loc="upper left")
edge = pd.read_csv(RES / "edge_shift.csv")
groups = [(v, l) for v in ("one-sided", "two-sided") for l in (0.0, 1.0, 2.0)]
data = [edge[(edge.variant == v) & (edge.lam == l)]["shift"].values for v, l in groups]
bp = ax[1].boxplot(data, patch_artist=True, widths=0.6, medianprops=dict(color="k"))
for i, b in enumerate(bp["boxes"]):
    b.set_facecolor("0.85" if i < 3 else "white"); b.set_edgecolor("k")
ax[1].set_xticks(range(1, 7), [f"{v.replace('one', '1').replace('two', '2')}\nλ = {int(l)}" for v, l in groups], fontsize=7)
ax[1].axhline(0, color="0.5", lw=0.8, ls=":")
ax[1].set(ylabel="peak shift (px)", title="(b) Edge-peak shift over all α, K, σ, x₀")
fig.tight_layout(); fig.savefig(FIG / "fig2_edge_shift.png"); plt.close(fig)

# ---------------- Figure 3: feature drift under perturbations
dm = pd.read_csv(RES / "stain_drift_mean.csv")
masks = ["Plain GL (no zero sum)", "Centre-projected GL", "Pure conformable (lam=0)",
         "Proposed (one-sided)", "Proposed (two-sided)", "Sobel"]
hatches = ["////", "\\\\", "..", "", "", "xx"]
faces = ["white", "white", "white", "0.45", "0.8", "white"]
perts = ["Brightness x0.8 (OD offset)", "H intensity x0.7", "H colour error 10 deg", "E colour error 10 deg"]
labels = ["Bright.\n×0.8", "H int.\n×0.7", "H-vec.\n10°", "E-vec.\n10°"]
panels = [("Synthetic H&E, exact model", "Fixed stain matrix", "(a) Exact image model, fixed V"),
          ("Synthetic H&E, noise + 8-bit", "Fixed stain matrix", "(b) Noise + 8-bit, fixed V"),
          ("IHC proxy (real tissue)", "Fixed stain matrix", "(c) Real tissue (IHC proxy), fixed V")]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True)
wbar = 0.13
for a_, (d, p, ttl) in zip(ax, panels):
    sub = dm[(dm.data == d) & (dm.pipeline == p)].set_index("perturbation")
    for j, m in enumerate(masks):
        vals = [sub.loc[q, m] for q in perts]
        a_.bar(np.arange(4) + (j - 2.5) * wbar, vals, wbar, facecolor=faces[j], edgecolor="k", hatch=hatches[j],
               lw=0.6, label=m.replace("(lam=0)", "(λ = 0)"))
    a_.set_xticks(range(4), labels, fontsize=7)
    a_.set_title(ttl, fontsize=8.5)
ax[0].set_ylabel("feature drift ρ")
ax[0].annotate("all zero-sum masks: ρ < 1e-12", xy=(1.5, 0.012), ha="center", fontsize=6.5)
ax[0].legend(frameon=False, fontsize=6.5, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "fig3_feature_drift.png"); plt.close(fig)

# ---------------- Figure 4: example images
import p4_tests_helpers as hp  # noqa: E402  (tissue generator shared with the tests)
rng = np.random.default_rng(11)
C = hp.synth_tissue(rng)
I = fm.od_to_rgb(np.einsum("ij,jrc->rci", fm.REFERENCE_V, C) + rng.normal(0, 0.01, C.shape[1:] + (3,)))
H = fm.concentrations(I, fm.REFERENCE_V)[0]
ihc = skdata.immunohistochemistry()[256:, 256:]
Hi = fm.hematoxylin(ihc, fm.macenko_stain_matrix(skdata.immunohistochemistry()))
ker2 = fm.two_sided_kernel(fm.mask(0.5, 1.0, 3))
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.8))
rows = [(I, H, "Synthetic H&E"), (ihc, Hi, "IHC proxy")]
for r, (img, Hc, nm) in enumerate(rows):
    ax[r, 0].imshow(img); ax[r, 0].set_title(f"{nm}: RGB", fontsize=8)
    ax[r, 1].imshow(Hc, cmap="gray_r"); ax[r, 1].set_title("Hematoxylin channel H", fontsize=8)
    ax[r, 2].imshow(fm.normalise(fm.grad_mag(Hc, ker2)), cmap="gray_r"); ax[r, 2].set_title("Proposed two-sided Ĝ", fontsize=8)
    ax[r, 3].imshow(fm.normalise(fm.sobel_mag(Hc)), cmap="gray_r"); ax[r, 3].set_title("Sobel Ĝ", fontsize=8)
for a_ in ax.ravel():
    a_.set_xticks([]); a_.set_yticks([])
fig.tight_layout(); fig.savefig(FIG / "fig4_examples.png"); plt.close(fig)
print("figures written:", sorted(p.name for p in FIG.iterdir()))
