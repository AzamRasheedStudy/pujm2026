"""Unit tests for fracmask (run: python -m pytest -q test_fracmask.py)."""
import numpy as np
import pytest

import fracmask as fm

ALPHAS = np.linspace(0.05, 0.95, 19)
RNG = np.random.default_rng(2026)


@pytest.mark.parametrize("K", [1, 2, 3, 5, 8, 12])
def test_F3_zero_sum_and_l1(K):
    for a in ALPHAS:
        for lam in (0.0, 0.5, 2.0):
            w = fm.mask(a, lam, K)
            assert abs(w.sum()) < 1e-12
            assert abs(np.abs(fm.caputo_weights(a, K)).sum() - 2.0) < 1e-12
            kap = fm.kappa_khalil(a, K)
            assert abs(np.abs(w).sum() - 2.0 * (kap + lam)) < 1e-12


def test_F3_general_h():
    for h in (0.25, 0.5, 2.0):
        w = fm.mask(0.4, 1.3, 6, h=h)
        kap = fm.kappa_khalil(0.4, 6 * h)
        assert abs(w.sum()) < 1e-12
        assert abs(np.abs(w).sum() - 2 * (kap / h + 1.3 * h ** -0.4)) < 1e-10


def test_T1_linf_norm_attained():
    w = fm.mask(0.6, 1.0, 4)
    ker = fm.left_kernel(w)
    f = np.zeros((1, 40))
    f[0, 20 - np.arange(5)] = np.sign(w)
    assert abs(fm.apply_kernel(f, ker, axis=1)[0, 20] - ker.l1) < 1e-12
    assert ker.freq_sup() <= ker.l1 + 1e-12


def test_T2b_noise_gain():
    w = fm.mask(0.5, 1.0, 3)
    ker = fm.left_kernel(w)
    sims = [np.sum(fm.apply_kernel(RNG.normal(0, 1, (32, 32)), ker, 1, "wrap") ** 2) for _ in range(3000)]
    assert abs(np.mean(sims) / (32 * 32 * ker.l2 ** 2) - 1) < 0.03


@pytest.mark.parametrize("two_sided", [False, True])
def test_T5_affine_invariance(two_sided):
    H = RNG.random((48, 48))
    w = fm.mask(0.35, 1.2, 4)
    ker = fm.two_sided_kernel(w) if two_sided else fm.left_kernel(w)
    for a, b in ((2.5, -1.0), (-0.7, 3.0)):
        G1 = fm.grad_mag(a * H + b, ker)
        assert np.abs(G1 - abs(a) * fm.grad_mag(H, ker)).max() < 1e-10


def test_two_sided_properties():
    w = fm.mask(0.5, 1.0, 4)
    t = fm.two_sided_kernel(w)
    assert abs(t.weights.sum()) < 1e-12
    assert abs(t.l1 - (np.abs(w).sum() - abs(w[0]))) < 1e-12
    # same response to a linear ramp as the left mask
    ramp = np.tile(np.arange(30.0), (1, 1))
    assert abs(fm.apply_kernel(ramp, t, 1)[0, 15] - fm.apply_kernel(ramp, fm.left_kernel(w), 1)[0, 15]) < 1e-12


def test_features_scale_invariant():
    G = RNG.random((64, 64)) ** 2
    phi = fm.features(G)
    assert len(phi) == len(fm.FEATURE_NAMES)
    assert np.abs(fm.features(3.7 * G) - phi).max() < 1e-9


def test_dmask_dalpha_matches_finite_difference():
    for h in (1.0, 0.5):
        a, lam, K, e = 0.41, 1.1, 5, 1e-6
        fd = (fm.mask(a + e, lam, K, h=h) - fm.mask(a - e, lam, K, h=h)) / (2 * e)
        assert np.abs(fd - fm.dmask_dalpha(a, lam, K, h=h)).max() < 1e-7


def test_stain_roundtrip_exact_od():
    V = fm.REFERENCE_V
    C = np.stack([RNG.gamma(2, 0.3, (20, 20)), RNG.gamma(2, 0.2, (20, 20))])
    OD = np.einsum("ij,jrc->rci", V, C)
    assert np.abs(fm.concentrations(OD, V, is_od=True) - C).max() < 1e-12


def test_macenko_recovers_reference_vectors():
    V = fm.REFERENCE_V
    C = np.stack([RNG.gamma(1.5, 0.4, (128, 128)), RNG.gamma(3, 0.15, (128, 128))])
    I = fm.od_to_rgb(np.einsum("ij,jrc->rci", V, C))
    Vh = fm.macenko_stain_matrix(I)
    cos = np.abs((Vh * V).sum(0))
    assert cos.min() > 0.97
