"""P6 gradient methods and fast features.

Every method maps a hematoxylin channel H (2-D float array) to a gradient magnitude G.
Features are the 15 scale-invariant features of P2/F4, computed faster than
fracmask.features but with identical values (checked in test_p6.py).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.feature import graycomatrix, graycoprops

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "04_P4_prototype"))
import fracmask as fm  # noqa: E402

# ----------------------------------------------------------------------------- fast operators

def dense(ker: fm.Kernel) -> np.ndarray:
    """Dense correlate1d weights for (Mf)(t) = sum_j c_j f(t - o_j)."""
    R = int(np.abs(ker.offsets).max())
    d = np.zeros(2 * R + 1)
    for c, o in zip(ker.weights, ker.offsets):
        d[R - int(o)] += c
    return d


def grad_mag(H: np.ndarray, ker: fm.Kernel, mode: str = "nearest") -> np.ndarray:
    """Same as fracmask.grad_mag with replicate ('nearest') or periodic ('wrap') boundaries."""
    d = dense(ker)
    gx = ndimage.correlate1d(H, d, axis=1, mode=mode)
    gy = ndimage.correlate1d(H, d, axis=0, mode=mode)
    return np.hypot(gx, gy)


def features(G: np.ndarray, levels: int = 16, bins: int = 64) -> np.ndarray:
    """The 15 features of fracmask.features, computed with one sort."""
    G = np.asarray(G, dtype=np.float64)
    s = np.sort(G, axis=None)
    q99 = _pct(s, 99)
    Gn = np.minimum(G / q99, 1.0) if q99 > 0 else np.zeros_like(G)
    x = Gn.ravel()
    xs = np.minimum(s / q99, 1.0) if q99 > 0 else np.zeros_like(s)      # sorted copy of x
    m = x.mean()
    c = x - m
    c2 = c * c
    m2, m3, m4 = c2.mean(), (c2 * c).mean(), (c2 * c2).mean()
    skew = m3 / m2 ** 1.5 if m2 > 0 else 0.0
    kurt = m4 / m2 ** 2 if m2 > 0 else 0.0
    hist, _ = np.histogram(x, bins=bins, range=(0.0, 1.0))
    p = hist[hist > 0] / hist.sum()
    out = [m, np.sqrt(m2), skew, kurt, _pct(xs, 50), _pct(xs, 90), -(p * np.log2(p)).sum()]
    Q = np.minimum((Gn * levels).astype(int), levels - 1).astype(np.uint8)
    P = graycomatrix(Q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=levels, symmetric=True, normed=True)
    for di in range(2):
        for prop in ("contrast", "correlation", "energy", "homogeneity"):
            out.append(graycoprops(P, prop)[di].mean())
    return np.nan_to_num(np.asarray(out, float))


def _pct(sorted_vals: np.ndarray, q: float) -> float:
    """np.percentile (linear interpolation) on an already sorted 1-D array."""
    n = len(sorted_vals)
    pos = (n - 1) * q / 100.0
    lo = int(np.floor(pos)); hi = min(lo + 1, n - 1)
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))

# ----------------------------------------------------------------------------- methods

def cf_mask(alpha: float, K: int) -> np.ndarray:
    """Caputo-Fabrizio (exponential-kernel) memory mask, our discretisation:
    sum_k exp(-alpha k / (1 - alpha)) [f(t-k) - f(t-k-1)] / (1 - alpha), k = 0..K-1.
    Telescoping differences make it zero-sum."""
    w = np.zeros(K + 1)
    for k in range(K):
        e = np.exp(-alpha * k / (1 - alpha)) / (1 - alpha)
        w[k] += e; w[k + 1] -= e
    return w


GABOR_FREQS, GABOR_THETAS = (0.1, 0.25), (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)


_GABOR_KERNELS = None


def gabor_mag(H: np.ndarray) -> np.ndarray:
    """Root-sum-square of Gabor magnitudes over 2 frequencies x 4 orientations.
    Same kernels as skimage.filters.gabor (gabor_kernel), applied by FFT with replicate padding."""
    global _GABOR_KERNELS
    from scipy.signal import fftconvolve
    from skimage.filters import gabor_kernel
    if _GABOR_KERNELS is None:
        _GABOR_KERNELS = [gabor_kernel(f, theta=t) for f in GABOR_FREQS for t in GABOR_THETAS]
    r = max(max(k.shape) for k in _GABOR_KERNELS) // 2 + 1
    P = np.pad(np.asarray(H, float), r, mode="edge")
    acc = np.zeros_like(P)
    for k in _GABOR_KERNELS:
        acc += np.abs(fftconvolve(P, k, mode="same")) ** 2
    return np.sqrt(acc[r:-r, r:-r])


@dataclass(frozen=True)
class Config:
    method: str                 # proposed2, proposed1, backward, sobel, plain_gl, centre_gl, cf, gabor
    alpha: float = 0.0
    lam: float = 0.0
    K: int = 0
    channel: str = "H"          # H (hematoxylin) or gray (no stain separation; ablation)

    @property
    def key(self) -> str:
        return f"{self.method}|a={self.alpha:g}|l={self.lam:g}|K={self.K}|{self.channel}"

    @property
    def family(self) -> str:
        return self.method + ("" if self.channel == "H" else "_gray")


def kernel_for(c: Config) -> fm.Kernel | None:
    if c.method == "proposed2":
        return fm.two_sided_kernel(fm.mask(c.alpha, c.lam, c.K))
    if c.method == "proposed1":
        return fm.left_kernel(fm.mask(c.alpha, c.lam, c.K))
    if c.method == "backward":
        return fm.left_kernel(np.array([1.0, -1.0]))
    if c.method == "plain_gl":
        return fm.left_kernel(fm.plain_gl_mask(c.alpha, c.K))
    if c.method == "centre_gl":
        return fm.left_kernel(fm.centre_projected_mask(c.alpha, c.lam, c.K))
    if c.method == "cf":
        return fm.left_kernel(cf_mask(c.alpha, c.K))
    return None


def gradient(H: np.ndarray, c: Config) -> np.ndarray:
    if c.method == "sobel":
        return np.hypot(ndimage.sobel(H, axis=1, mode="nearest"), ndimage.sobel(H, axis=0, mode="nearest"))
    if c.method == "gabor":
        return gabor_mag(H)
    return grad_mag(H, kernel_for(c))


def default_grid(size: str = "full") -> list[Config]:
    """Pre-registered configuration grid (P6 analysis plan, Section 3)."""
    A = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    L, KS = [0.5, 1.0, 2.0], [2, 3, 5]
    A5, A3 = [0.1, 0.3, 0.5, 0.7, 0.9], [0.3, 0.5, 0.7]
    if size == "full":            # BreakHis: 81 + 12 + 12 + 3 + 30 = 138 configurations
        g = [Config("proposed2", a, l, k) for a in A for l in L for k in KS]
        sub = [Config("proposed1", a, l, k) for a in A3 for l in L[1:] for k in KS[1:]]
        sub += [Config("proposed2", a, l, k, "gray") for a in A3 for l in L[1:] for k in KS[1:]]
        base = [Config("plain_gl", a, 0, k) for a in A5 for k in KS[1:]]
        base += [Config("centre_gl", a, 1.0, k) for a in A5 for k in KS[1:]]
        base += [Config("cf", a, 0, k) for a in A5 for k in KS[1:]]
    elif size == "core":          # PCam: 45 + 3 + 9 = 57 configurations
        g = [Config("proposed2", a, l, k) for a in A5 for l in L for k in KS]
        sub = []
        base = [Config(m, a, 1.0 if m == "centre_gl" else 0, 3) for m in ("plain_gl", "centre_gl", "cf") for a in A3]
    elif size == "mini":          # tests
        g = [Config("proposed2", a, 1.0, 3) for a in (0.3, 0.7)]
        sub = [Config("proposed1", 0.5, 1.0, 3), Config("proposed2", 0.5, 1.0, 3, "gray")]
        base = [Config("plain_gl", 0.5, 0, 3), Config("cf", 0.5, 0, 3)]
    else:
        raise ValueError(size)
    base = [Config("backward"), Config("sobel"), Config("gabor")] + base
    return list(dict.fromkeys(g + sub + base))
