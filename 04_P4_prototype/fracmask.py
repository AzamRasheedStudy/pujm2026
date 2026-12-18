"""fracmask: generalized conformable fractional mask operators.

PUJM-Research 2026, phase P4 (prototype). Implements the objects fixed in P2
and proved in P3:

  F1-F3  w_k = kappa_alpha * d_k / h + lam * h**(-alpha) * gtilde_k,  k = 0..K
         d = (1, -1) (p = 1), gtilde = Grunwald-Letnikov weights with the
         Caputo end-point correction gtilde_K = -S_{K-1}, so sum(w) = 0.
         kappa_alpha = tstar**(1 - alpha) (Khalil weight frozen at tstar = L = K*h).
  F4     H&E pipeline: optical density, Macenko stain matrix, hematoxylin
         channel by pseudoinverse (negative values kept, as P3/T4 requires),
         gradient magnitude, scale-invariant features.

Convention: a kernel is a pair (weights, offsets) acting as
    (M f)(t) = sum_j weights[j] * f(t - offsets[j])
along one image axis, with replicate ('edge') or periodic ('wrap') boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from skimage.feature import graycomatrix, graycoprops

# ----------------------------------------------------------------------------
# Weights (F2-F3)
# ----------------------------------------------------------------------------

def gl_weights(alpha: float, K: int) -> np.ndarray:
    """Grunwald-Letnikov weights g_0..g_K: g_0 = 1, g_k = (1 - (alpha+1)/k) g_{k-1}."""
    g = np.empty(K + 1)
    g[0] = 1.0
    for k in range(1, K + 1):
        g[k] = (1.0 - (alpha + 1.0) / k) * g[k - 1]
    return g


def caputo_weights(alpha: float, K: int) -> np.ndarray:
    """Caputo-corrected weights: gtilde_k = g_k (k < K), gtilde_K = -S_{K-1}."""
    g = gl_weights(alpha, K)
    g[K] = -g[:K].sum()
    return g


def dgl_dalpha(alpha: float, K: int) -> np.ndarray:
    """Exact derivative of g_k in alpha (Lemma A3): -g_k * sum_{j<=k} 1/(j-1-alpha)."""
    g = gl_weights(alpha, K)
    d = np.zeros(K + 1)
    acc = 0.0
    for k in range(1, K + 1):
        acc += 1.0 / (k - 1 - alpha)
        d[k] = -g[k] * acc
    return d


def kappa_khalil(alpha: float, tstar: float) -> float:
    """Khalil conformable weight frozen at tstar: kappa_alpha = tstar**(1 - alpha)."""
    return float(tstar) ** (1.0 - alpha)


def local_stencil(p: int, K: int) -> np.ndarray:
    d = np.zeros(K + 1)
    if p == 1:
        d[0], d[1] = 1.0, -1.0
    elif p == 2:
        if K < 2:
            raise ValueError("p = 2 needs K >= 2")
        d[0], d[1], d[2] = 1.5, -2.0, 0.5
    else:
        raise ValueError("p must be 1 or 2")
    return d


def mask(alpha: float, lam: float, K: int, h: float = 1.0, p: int = 1,
         tstar: float | None = None, kappa: float | None = None) -> np.ndarray:
    """Mask weights w_0..w_K (F2). Defaults: p = 1, tstar = L = K*h (P2 decision)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if K < 1 or lam < 0 or h <= 0:
        raise ValueError("need K >= 1, lam >= 0, h > 0")
    L = K * h
    kap = kappa if kappa is not None else kappa_khalil(alpha, L if tstar is None else tstar)
    return kap * local_stencil(p, K) / h + lam * h ** (-alpha) * caputo_weights(alpha, K)


def dmask_dalpha(alpha: float, lam: float, K: int, h: float = 1.0, p: int = 1,
                 tstar: float | None = None) -> np.ndarray:
    """Exact derivative of the mask in alpha (used for Lambda_K, Theorem T3)."""
    ts = K * h if tstar is None else tstar
    dkap = -np.log(ts) * ts ** (1.0 - alpha)
    dg = dgl_dalpha(alpha, K)
    dgt = dg.copy()
    dgt[K] = -dg[:K].sum()
    hpow = h ** (-alpha)
    return dkap * local_stencil(p, K) / h + lam * hpow * (dgt - np.log(h) * caputo_weights(alpha, K))


def plain_gl_mask(alpha: float, K: int, h: float = 1.0) -> np.ndarray:
    """Baseline: uncorrected GL mask h^-alpha * g_k (non-zero sum S_K)."""
    return h ** (-alpha) * gl_weights(alpha, K)


def centre_projected_mask(alpha: float, lam: float, K: int, h: float = 1.0) -> np.ndarray:
    """Baseline from the earlier diagram: plain GL + local term, then w_0 <- w_0 - sum(w)."""
    w = kappa_khalil(alpha, K * h) * local_stencil(1, K) / h + lam * h ** (-alpha) * gl_weights(alpha, K)
    w[0] -= w.sum()
    return w

# ----------------------------------------------------------------------------
# Kernels and application
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Kernel:
    weights: np.ndarray
    offsets: np.ndarray
    name: str = ""

    @property
    def l1(self) -> float:
        return float(np.abs(self.weights).sum())

    @property
    def l2(self) -> float:
        return float(np.sqrt((self.weights ** 2).sum()))

    def freq_sup(self, n: int = 8192) -> float:
        om = np.linspace(0, 2 * np.pi, n, endpoint=False)
        resp = (self.weights[None, :] * np.exp(-1j * om[:, None] * self.offsets[None, :])).sum(1)
        return float(np.abs(resp).max())


def left_kernel(w: np.ndarray, name: str = "") -> Kernel:
    """One-sided (left) kernel: (Mf)(t) = sum_k w_k f(t - k)."""
    w = np.asarray(w, float)
    return Kernel(w, np.arange(len(w)), name)


def two_sided_kernel(w: np.ndarray, name: str = "") -> Kernel:
    """Average of the left mask and its mirrored right mask -sum_k w_k f(t + k).

    Antisymmetric, zero-sum, l1 norm = ||w||_1 - |w_0| <= ||w||_1, so every bound carries over.
    """
    w = np.asarray(w, float)
    K = len(w) - 1
    offs = np.r_[np.arange(-K, 0), np.arange(1, K + 1)]
    wts = np.r_[-w[1:][::-1] / 2.0, w[1:] / 2.0]
    return Kernel(wts, offs, name)


def apply_kernel(f: np.ndarray, ker: Kernel, axis: int, mode: str = "edge") -> np.ndarray:
    """Apply a 1-D kernel along `axis` with replicate ('edge') or periodic ('wrap') boundaries."""
    f = np.asarray(f, float)
    offs = ker.offsets.astype(int)
    left = max(0, int(offs.max()))
    right = max(0, int(-offs.min()))
    pad = [(0, 0)] * f.ndim
    pad[axis] = (left, right)
    P = np.pad(f, pad, mode=mode)
    n = f.shape[axis]
    out = np.zeros_like(f)
    for c, o in zip(ker.weights, offs):
        if c != 0.0:
            out += c * np.take(P, np.arange(left - o, left - o + n), axis=axis)
    return out


def gradient(H: np.ndarray, ker: Kernel, mode: str = "edge") -> tuple[np.ndarray, np.ndarray]:
    """Directional pair (M_x H, M_y H): x along columns (axis 1), y along rows (axis 0)."""
    return apply_kernel(H, ker, axis=1, mode=mode), apply_kernel(H, ker, axis=0, mode=mode)


def grad_mag(H: np.ndarray, ker: Kernel, mode: str = "edge") -> np.ndarray:
    gx, gy = gradient(H, ker, mode)
    return np.hypot(gx, gy)


def sobel_mag(H: np.ndarray) -> np.ndarray:
    """Classical Sobel gradient magnitude, replicate boundaries (baseline)."""
    from scipy import ndimage
    return np.hypot(ndimage.sobel(H, axis=1, mode="nearest"), ndimage.sobel(H, axis=0, mode="nearest"))

# ----------------------------------------------------------------------------
# Stain separation (F4, A4)
# ----------------------------------------------------------------------------

RUIFROK_H = np.array([0.650, 0.704, 0.286])
RUIFROK_E = np.array([0.072, 0.990, 0.105])
REFERENCE_V = np.c_[RUIFROK_H / np.linalg.norm(RUIFROK_H), RUIFROK_E / np.linalg.norm(RUIFROK_E)]


def rgb_to_od(I: np.ndarray) -> np.ndarray:
    """OD = -log10((I + 1) / 255), per channel."""
    return -np.log10((np.asarray(I, float) + 1.0) / 255.0)


def od_to_rgb(OD: np.ndarray, quantize: bool = True) -> np.ndarray:
    I = 255.0 * 10.0 ** (-OD) - 1.0
    I = np.clip(I, 0, 255)
    return np.round(I).astype(np.uint8) if quantize else I


def macenko_stain_matrix(I: np.ndarray, beta: float = 0.15, pct: float = 1.0) -> np.ndarray:
    """Macenko et al. (2009) stain matrix, columns (hematoxylin, eosin), unit norm."""
    OD = rgb_to_od(I).reshape(-1, 3)
    OD = OD[np.all(OD > beta, axis=1)]
    if len(OD) < 10:
        raise ValueError("too few tissue pixels for stain estimation")
    _, vecs = np.linalg.eigh(np.cov(OD, rowvar=False))
    E = vecs[:, [2, 1]]
    if E[0, 0] < 0:
        E[:, 0] *= -1
    if E[0, 1] < 0:
        E[:, 1] *= -1
    T = OD @ E
    phi = np.arctan2(T[:, 1], T[:, 0])
    lo, hi = np.percentile(phi, pct), np.percentile(phi, 100 - pct)
    v1 = E @ np.array([np.cos(lo), np.sin(lo)])
    v2 = E @ np.array([np.cos(hi), np.sin(hi)])
    V = np.c_[v1, v2] if v1[0] > v2[0] else np.c_[v2, v1]
    V = V * np.sign(V.sum(axis=0, keepdims=True))
    return V / np.linalg.norm(V, axis=0, keepdims=True)


def concentrations(I_or_OD: np.ndarray, V: np.ndarray, is_od: bool = False) -> np.ndarray:
    """C = V^+ OD, shape (2, rows, cols). Negative values are kept (P3, T4 remark)."""
    OD = I_or_OD if is_od else rgb_to_od(I_or_OD)
    r, c, _ = OD.shape
    C = np.linalg.pinv(V) @ OD.reshape(-1, 3).T
    return C.reshape(2, r, c)


def hematoxylin(I: np.ndarray, V: np.ndarray | None = None) -> np.ndarray:
    """Hematoxylin channel H; V estimated by Macenko when not given."""
    if V is None:
        V = macenko_stain_matrix(I)
    return concentrations(I, V)[0]

# ----------------------------------------------------------------------------
# Scale-invariant features (F4 step 5)
# ----------------------------------------------------------------------------

FEATURE_NAMES = (
    ["edge_mean", "edge_std", "edge_skew", "edge_kurtosis", "edge_p50", "edge_p90", "entropy64"]
    + [f"glcm_{p}_d{d}" for d in (1, 2) for p in ("contrast", "correlation", "energy", "homogeneity")]
)


def normalise(G: np.ndarray) -> np.ndarray:
    q = np.percentile(G, 99)
    return np.minimum(G / q, 1.0) if q > 0 else np.zeros_like(G)


def features(G: np.ndarray, levels: int = 16, bins: int = 64) -> np.ndarray:
    """15 features of the normalised gradient field; phi(c*G) = phi(G) for c > 0."""
    Gn = normalise(G)
    x = Gn.ravel()
    hist, _ = np.histogram(x, bins=bins, range=(0.0, 1.0))
    p = hist[hist > 0] / hist.sum()
    out = [x.mean(), x.std(), stats.skew(x), stats.kurtosis(x, fisher=False),
           np.percentile(x, 50), np.percentile(x, 90), -(p * np.log2(p)).sum()]
    Q = np.minimum((Gn * levels).astype(int), levels - 1).astype(np.uint8)
    P = graycomatrix(Q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=levels, symmetric=True, normed=True)
    for di in range(2):
        for prop in ("contrast", "correlation", "energy", "homogeneity"):
            out.append(graycoprops(P, prop)[di].mean())
    return np.nan_to_num(np.asarray(out, float))


def feature_drift(phi_ref: np.ndarray, phi_new: np.ndarray) -> float:
    """rho = ||phi' - phi|| / ||phi||  (P2 evaluation metric)."""
    return float(np.linalg.norm(phi_new - phi_ref) / np.linalg.norm(phi_ref))
