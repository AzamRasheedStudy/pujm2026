"""Pooled Macenko stain estimation (P5).

Estimates one stain matrix from optical-density pixels pooled over many
images (one patient, one slide, or one training fold), as P4 recommended:
per-patch estimation dominated feature drift.
"""
from __future__ import annotations

import numpy as np

RUIFROK_H = np.array([0.650, 0.704, 0.286]) / np.linalg.norm([0.650, 0.704, 0.286])
RUIFROK_E = np.array([0.072, 0.990, 0.105]) / np.linalg.norm([0.072, 0.990, 0.105])


def rgb_to_od(I: np.ndarray) -> np.ndarray:
    """OD = -log10((I + 1) / 255), same convention as fracmask (P2, A4)."""
    return -np.log10((np.asarray(I, dtype=np.float64) + 1.0) / 255.0)


def tissue_mask(OD: np.ndarray, beta: float = 0.15, rule: str = "norm") -> np.ndarray:
    """Tissue pixels. rule='norm': ||OD||_2 > beta (default, keeps eosin-only stroma);
    rule='all': every channel > beta (common Macenko implementations; drops pale eosin pixels,
    whose red-channel OD is small, and so biases the eosin vector)."""
    if rule == "norm":
        return np.linalg.norm(OD, axis=-1) > beta
    if rule == "all":
        return np.all(OD > beta, axis=-1)
    raise ValueError("rule must be 'norm' or 'all'")


def tissue_od_sample(I: np.ndarray, n: int, rng: np.random.Generator, beta: float = 0.15,
                     rule: str = "norm") -> np.ndarray:
    """Random sample of up to n tissue pixels, shape (m, 3)."""
    OD = rgb_to_od(I[..., :3]).reshape(-1, 3)
    OD = OD[tissue_mask(OD, beta, rule)]
    if len(OD) > n:
        OD = OD[rng.choice(len(OD), n, replace=False)]
    return OD.astype(np.float32)


def macenko_from_od(OD: np.ndarray, pct: float = 1.0) -> np.ndarray:
    """Macenko et al. (2009) on pooled tissue OD pixels; columns (H, E), unit norm."""
    OD = np.asarray(OD, dtype=np.float64)
    if len(OD) < 100:
        raise ValueError(f"only {len(OD)} tissue pixels; need at least 100")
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


def describe(V: np.ndarray) -> dict:
    """Flatten V and report its angles to the Ruifrok reference vectors (degrees)."""
    ang = lambda a, b: float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))
    return dict(h_r=V[0, 0], h_g=V[1, 0], h_b=V[2, 0], e_r=V[0, 1], e_g=V[1, 1], e_b=V[2, 1],
                angle_h_to_ruifrok=ang(V[:, 0], RUIFROK_H), angle_e_to_ruifrok=ang(V[:, 1], RUIFROK_E),
                sigma_min=float(np.linalg.svd(V, compute_uv=False).min()))
