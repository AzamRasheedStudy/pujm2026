"""P4 step 2: edge-shift test and stain / brightness tests (T4, T5)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.special import ndtr
from skimage import data as skdata

import fracmask as fm

OUT = Path("results"); OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(2026)

# --------------------------------------------------------------------------- edge shift
def peak_position(resp):
    i = int(np.argmax(resp[5:-5])) + 5
    y0, y1, y2 = resp[i - 1], resp[i], resp[i + 1]
    den = y0 - 2 * y1 + y2
    return i + (0.5 * (y0 - y2) / den if den != 0 else 0.0)

x = np.arange(128.0)
rows = []
for sigma in (0.0, 1.0, 2.0):
    for x0 in (63.25, 63.5, 63.75):
        f = (x > x0).astype(float) if sigma == 0 else ndtr((x - x0) / sigma)
        for K in (2, 3, 4, 5):
            for lam in (0.0, 1.0, 2.0):
                for a in (0.1, 0.3, 0.5, 0.7, 0.9):
                    w = fm.mask(a, lam, K)
                    for side, ker in (("one-sided", fm.left_kernel(w)), ("two-sided", fm.two_sided_kernel(w))):
                        r = np.abs(fm.apply_kernel(f[None, :], ker, 1)[0])
                        rows.append(dict(sigma=sigma, x0=x0, K=K, lam=lam, alpha=a, variant=side,
                                         shift=peak_position(r) - x0))
edge = pd.DataFrame(rows)
# reference: backward difference = one-sided at lam = 0 (any alpha, shape independent of alpha)
ref = edge[(edge.lam == 0) & (edge.variant == "one-sided")].groupby(["sigma", "x0", "K"])["shift"].mean().rename("shift_backward")
edge = edge.join(ref, on=["sigma", "x0", "K"])
edge["excess_shift"] = edge["shift"] - edge["shift_backward"]
edge.to_csv(OUT / "edge_shift.csv", index=False)
edge_summary = (edge.groupby(["variant", "lam"])
                .agg(mean_shift=("shift", "mean"), max_abs_shift=("shift", lambda s: s.abs().max()),
                     max_excess=("excess_shift", "max"))
                .reset_index())
edge_summary.to_csv(OUT / "edge_shift_summary.csv", index=False)

# --------------------------------------------------------------------------- tissue generators
from p4_tests_helpers import synth_tissue  # noqa: E402

# --------------------------------------------------------------------------- masks compared
A, LAM, K = 0.5, 1.0, 3
MASKS = {
    "Proposed (one-sided)": lambda H: fm.grad_mag(H, fm.left_kernel(fm.mask(A, LAM, K))),
    "Proposed (two-sided)": lambda H: fm.grad_mag(H, fm.two_sided_kernel(fm.mask(A, LAM, K))),
    "Pure conformable (lam=0)": lambda H: fm.grad_mag(H, fm.left_kernel(fm.mask(A, 0.0, K))),
    "Plain GL (no zero sum)": lambda H: fm.grad_mag(H, fm.left_kernel(fm.plain_gl_mask(A, K))),
    "Centre-projected GL": lambda H: fm.grad_mag(H, fm.left_kernel(fm.centre_projected_mask(A, LAM, K))),
    "Sobel": fm.sobel_mag,
}

def bright_ideal(I, c, quantize=True):
    J = c * (np.asarray(I, float) + 1) - 1
    return np.round(np.clip(J, 0, 255)).astype(np.uint8) if quantize else J
def bright_gain(I, c): return np.round(np.clip(c * I.astype(float), 0, 255)).astype(np.uint8)

def rotate_col(V, col, theta_deg):
    """Rotate column `col` of V towards the other column by theta, in their plane."""
    a, b = V[:, col], V[:, 1 - col]
    b_perp = b - (b @ a) * a; b_perp /= np.linalg.norm(b_perp)
    t = np.deg2rad(theta_deg)
    W = V.copy(); W[:, col] = np.cos(t) * a + np.sin(t) * b_perp
    return W

def render(C, V, noise=None, exact=False):
    OD = np.einsum("ij,jrc->rci", V, C)
    if exact:
        return 255.0 * 10.0 ** (-OD) - 1.0          # float image, no noise, no clipping, no rounding
    if noise is not None:
        OD = OD + noise
    return fm.od_to_rgb(OD.clip(0))

def run_suite(items, pipeline_V):
    """items: list of (I_ref, {name: I_perturbed}); pipeline_V None -> Macenko per image."""
    res = []
    for I0, perts in items:
        V0 = fm.macenko_stain_matrix(I0) if pipeline_V is None else pipeline_V
        H0 = fm.concentrations(I0, V0)[0]
        phi0 = {m: fm.features(g(H0)) for m, g in MASKS.items()}
        for pname, I1 in perts.items():
            V1 = fm.macenko_stain_matrix(I1) if pipeline_V is None else pipeline_V
            H1 = fm.concentrations(I1, V1)[0]
            for m, g in MASKS.items():
                res.append(dict(perturbation=pname, mask=m, rho=fm.feature_drift(phi0[m], fm.features(g(H1)))))
    return pd.DataFrame(res)

V = fm.REFERENCE_V
exact_items, real_items, t4_rows, clip_rows = [], [], [], []
for i in range(10):
    C = synth_tissue(RNG)
    noise = RNG.normal(0, 0.01, C.shape[1:] + (3,))
    for exact, store in ((True, exact_items), (False, real_items)):
        I0 = render(C, V, noise, exact)
        perts = {f"Brightness x{c} (OD offset)": bright_ideal(I0, c, quantize=not exact) for c in (0.8, 1.2)}
        if not exact:
            perts.update({f"Brightness x{c} (camera gain)": bright_gain(I0, c) for c in (0.8, 1.2)})
            for c in (0.8, 1.2):
                clip_rows.append(dict(patch=i, c=c, clipped_pct=100 * np.mean(c * (I0.astype(float) + 1) - 1 > 255)))
        perts.update({f"H intensity x{s}": render(np.stack([s * C[0], C[1]]), V, noise, exact) for s in (0.7, 1.3)})
        for th in (5, 10):
            perts[f"H colour error {th} deg"] = render(C, rotate_col(V, 0, th), noise, exact)
            perts[f"E colour error {th} deg"] = render(C, rotate_col(V, 1, th), noise, exact)
        store.append((I0, perts))
    # exact-OD check of T4: true matrix Vt (eosin rotated), estimate = reference V
    for th in (2, 5, 10):
        for col in (0, 1):
            Vt = rotate_col(V, col, th)
            OD = np.einsum("ij,jrc->rci", Vt, C)
            Delta = V - Vt
            eps = np.linalg.norm(Delta, 2) / np.linalg.svd(Vt, compute_uv=False).min()
            D = np.linalg.pinv(V) @ Delta
            Hh = fm.concentrations(OD, V, is_od=True)[0]
            ker = fm.left_kernel(fm.mask(A, LAM, K))
            ident = np.abs(Hh - ((1 - D[0, 0]) * C[0] - D[0, 1] * C[1])).max()
            lhs = np.linalg.norm(fm.grad_mag(Hh, ker, "wrap") / abs(1 - D[0, 0]) - fm.grad_mag(C[0], ker, "wrap"))
            mid = abs(D[0, 1]) / abs(1 - D[0, 0]) * np.linalg.norm(fm.grad_mag(C[1], ker, "wrap"))
            rhs = eps / (1 - 2 * eps) * np.sqrt(2) * ker.freq_sup() * np.linalg.norm(C[1])
            t4_rows.append(dict(patch=i, error_in=("hematoxylin" if col == 0 else "eosin"), theta_deg=th,
                                eps=eps, delta11=D[0, 0], delta12=D[0, 1], identity_err=ident,
                                lhs=lhs, middle_bound=mid, final_bound=rhs,
                                lhs_over_middle=(lhs / mid) if mid > 1e-12 else np.nan, lhs_over_final=lhs / rhs))
t4 = pd.DataFrame(t4_rows); t4.to_csv(OUT / "T4_check_synthetic.csv", index=False)
clip = pd.DataFrame(clip_rows); clip.to_csv(OUT / "brightness_clipping.csv", index=False)

parts = [run_suite(exact_items, V).assign(data="Synthetic H&E, exact model", pipeline="Fixed stain matrix"),
         run_suite(real_items, V).assign(data="Synthetic H&E, noise + 8-bit", pipeline="Fixed stain matrix"),
         run_suite(real_items, None).assign(data="Synthetic H&E, noise + 8-bit", pipeline="Macenko per image")]

# real stained tissue proxy: scikit-image IHC (hematoxylin + DAB), 4 tiles of 256 x 256
ihc = skdata.immunohistochemistry()
V_ihc = fm.macenko_stain_matrix(ihc)
proxy_items = []
for r0 in (0, 256):
    for c0 in (0, 256):
        I0 = ihc[r0:r0 + 256, c0:c0 + 256]
        OD = fm.rgb_to_od(I0)
        Cc = fm.concentrations(OD, V_ihc, is_od=True)
        perts = {f"Brightness x{c} (OD offset)": bright_ideal(I0, c) for c in (0.8, 1.2)}
        perts.update({f"Brightness x{c} (camera gain)": bright_gain(I0, c) for c in (0.8, 1.2)})
        for s in (0.7, 1.3):
            perts[f"H intensity x{s}"] = fm.od_to_rgb((OD + (s - 1) * np.einsum("i,rc->rci", V_ihc[:, 0], Cc[0])).clip(0))
        for th in (5, 10):
            for col, nm in ((0, "H"), (1, "E")):
                Vt = rotate_col(V_ihc, col, th)
                dOD = np.einsum("i,rc->rci", Vt[:, col] - V_ihc[:, col], Cc[col])
                perts[f"{nm} colour error {th} deg"] = fm.od_to_rgb((OD + dOD).clip(0))
        proxy_items.append((I0, perts))
parts += [run_suite(proxy_items, V_ihc).assign(data="IHC proxy (real tissue)", pipeline="Fixed stain matrix"),
          run_suite(proxy_items, None).assign(data="IHC proxy (real tissue)", pipeline="Macenko per image")]

drift = pd.concat(parts)
drift.to_csv(OUT / "stain_drift_raw.csv", index=False)
drift_mean = drift.groupby(["data", "pipeline", "perturbation", "mask"]).rho.mean().unstack("mask").reset_index()
drift_mean.to_csv(OUT / "stain_drift_mean.csv", index=False)

summary = dict(
    edge=edge_summary.round(4).to_dict(orient="records"),
    T4_identity_err_max=float(t4.identity_err.max()),
    T4_H_error_lhs_max=float(t4[t4.error_in == "hematoxylin"].lhs.max()),
    T4_E_error_lhs_over_middle_max=float(t4[t4.error_in == "eosin"].lhs_over_middle.max()),
    T4_E_error_lhs_over_final_max=float(t4[t4.error_in == "eosin"].lhs_over_final.max()),
    T4_eps_mean=t4.groupby(["error_in", "theta_deg"]).eps.mean().round(4).reset_index().to_dict(orient="records"),
    clipped_pct_mean=clip.groupby("c").clipped_pct.mean().round(3).to_dict(),
    V_ihc=np.round(V_ihc, 4).tolist(),
)
(OUT / "tests_summary.json").write_text(json.dumps(summary, indent=2))
print(edge_summary.round(3).to_string())
print(t4.groupby(["error_in", "theta_deg"])[["eps", "delta11", "delta12", "identity_err", "lhs", "lhs_over_middle", "lhs_over_final"]].max())
print(clip.groupby("c").clipped_pct.mean())
pd.set_option("display.width", 250)
print(drift_mean.round(4).to_string())
