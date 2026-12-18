"""Synthetic tissue generator shared by p4_tests.py and p4_figures.py."""
import numpy as np
from scipy import ndimage


def synth_tissue(rng, n=256):
    H = np.full((n, n), 0.08)
    E = ndimage.gaussian_filter(rng.random((n, n)), 6)
    E = 0.15 + 0.5 * (E - E.min()) / (E.max() - E.min())
    yy, xx = np.mgrid[:n, :n]
    for _ in range(int(rng.integers(40, 70))):
        cy, cx = rng.uniform(0, n, 2); ry, rx = rng.uniform(4, 9, 2); th = rng.uniform(0, np.pi)
        u = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)
        v = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
        m = (u / rx) ** 2 + (v / ry) ** 2 <= 1
        H[m] = rng.uniform(0.5, 1.1); E[m] *= 0.4
    H = H * (1 + 0.15 * ndimage.gaussian_filter(rng.normal(size=(n, n)), 1))
    H = ndimage.gaussian_filter(H, 1.0)
    return np.stack([H, E]).clip(0)
