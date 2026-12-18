"""P3 cross-checks of the constants used in the proofs."""
import numpy as np
from math import gamma, lgamma, log, exp
from scipy.integrate import quad
from scipy.special import zeta

def gl(a, K):
    g = np.empty(K + 1); g[0] = 1.0
    for k in range(1, K + 1):
        g[k] = (1 - (a + 1) / k) * g[k - 1]
    return g

out = {}
alphas = np.linspace(0.01, 0.99, 99)
N = 5000

# Lemma A1: signs, g_n = -(a/n) S_{n-1}, S_n product formula, T_k closed form
e_id, e_prod, e_T, sign_bad = 0.0, 0.0, 0.0, 0
for a in alphas:
    g = gl(a, N); S = np.cumsum(g); T = np.cumsum(S)
    sign_bad += int((g[1:] >= 0).sum())
    n = np.arange(1, N + 1)
    e_id = max(e_id, np.abs(g[1:] + a / n * S[:-1]).max())
    prod = np.exp(np.cumsum(np.log((n - a) / n)))
    e_prod = max(e_prod, np.abs(S[1:] - prod).max())
    k = np.arange(0, N + 1)
    Tclosed = np.exp([lgamma(kk + 2 - a) - lgamma(2 - a) - lgamma(kk + 1) for kk in k])
    e_T = max(e_T, np.abs(T / Tclosed - 1).max())
out["A1a_sign_violations"] = sign_bad
out["A1b_identity_gn_err"] = e_id
out["A1b_product_formula_err"] = e_prod
out["A1c_T_closed_form_relerr"] = e_T

# Lemma A2: Gautschi node bound and decay bounds
r_node, r_g, r_S = 0.0, 0.0, 0.0
for a in alphas:
    g = gl(a, N); S = np.cumsum(g); T = np.cumsum(S)
    k = np.arange(0, N + 1)
    node = np.abs(gamma(2 - a) * T - (k + 1) ** (1 - a)) / (k + 1) ** (-a)
    r_node = max(r_node, node.max())
    n = np.arange(1, N + 1)
    r_g = max(r_g, (np.abs(g[1:]) / (2 * n ** (-1 - a))).max())
    r_S = max(r_S, (S[1:] * gamma(1 - a) / n ** (-a)).max())
out["A2_node_bound_max_ratio(<=1)"] = r_node
out["A2_g_decay_max_ratio(<=1)"] = r_g
out["A2_S_upper_max_ratio(<1)"] = r_S

# Lemma A3: derivative bound |dg_k| <= |g_k|(1/a + 1/(1-a) + 1 + ln k)
r_d = 0.0
for a in alphas:
    g = gl(a, 400)
    for k in range(1, 401):
        d = -g[k] * sum(1.0 / (j - 1 - a) for j in range(1, k + 1))
        bound = abs(g[k]) * (1 / a + 1 / (1 - a) + 1 + log(k))
        r_d = max(r_d, abs(d) / bound)
out["A3_derivative_bound_max_ratio(<=1)"] = r_d

# L1 explicit bound vs observed error
f = lambda s: np.sin(2 * s) + 0.3 * s ** 2
f1 = lambda s: 2 * np.cos(2 * s) + 0.6 * s
f2max = lambda lo, hi: max(abs(-4 * np.sin(2 * x) + 0.6) for x in np.linspace(lo, hi, 4001))
t, L, kap, lam = 1.7, 0.8, 1.0, 1.0
worst = 0.0
for a in (0.1, 0.3, 0.5, 0.8, 0.95):
    exact_mem = quad(lambda u: f1(t - u), 0, L, weight="alg", wvar=(-a, 0), limit=400)[0] / gamma(1 - a)
    F2 = f2max(t - L, t)
    for K in (2, 3, 5, 10, 40, 160, 640):
        h = L / K
        g = gl(a, K); gt = g.copy(); gt[K] = -g[:K].sum()
        w = np.zeros(K + 1); w[0] += kap / h; w[1] -= kap / h; w += lam * h ** (-a) * gt
        err = abs(sum(w[k] * f(t - k * h) for k in range(K + 1)) - (kap * f1(t) + lam * exact_mem))
        bound = kap * 0.5 * h * F2 + lam * h * (L ** (-a) * abs(f1(t - L)) + (3 + 1 / (1 - a)) * L ** (1 - a) * F2) / gamma(2 - a)
        worst = max(worst, err / bound)
out["L1_explicit_bound_max_ratio(<=1)"] = worst

# T1: l2 norm of periodic M equals max over DFT grid (power iteration)
rng = np.random.default_rng(7)
gap = 0.0
for _ in range(20):
    a, K, n = rng.uniform(0.1, 0.9), int(rng.integers(1, 8)), int(rng.integers(9, 40))
    g = gl(a, K); gt = g.copy(); gt[K] = -g[:K].sum()
    w = gt.copy(); w[0] += 1; w[1] -= 1
    C = np.zeros((n, n))
    for i in range(n):
        for k in range(K + 1):
            C[i, (i - k) % n] += w[k]
    sv = np.linalg.svd(C, compute_uv=False).max()
    grid = np.abs(np.fft.fft(np.r_[w, np.zeros(n - K - 1)])).max()
    gap = max(gap, abs(sv - grid))
out["T1_l2_norm_vs_DFT_grid_max_gap"] = gap

# T3: closed-form majorant mu_bar(a,b) vs observed mu_K
# mu_bar(a,b) = 4 * sum_k k^(-1-a) * (1/a + 1/(1-b) + 1 + ln k) = 4 * [c*zeta(1+a) - zeta'(1+a)].
# Summed exactly through zeta and its derivative: the series converges too slowly to truncate
# (about 290.7 after 1e5 terms and 308.1 after 1e6, against the exact 345.75).
a_, b_ = 0.2, 0.8
s_, c_ = 1.0 + a_, 1 / a_ + 1 / (1 - b_) + 1
dzeta = (zeta(s_ + 1e-6, 1) - zeta(s_ - 1e-6, 1)) / 2e-6
mu_bar = 4 * (c_ * zeta(s_, 1) - dzeta)
out["T3_mu_bar_[0.2,0.8]"] = round(float(mu_bar), 2)

# T4: Weyl bound and ||D|| <= eps/(1-eps)
worst4 = 0.0
def unit(v): return v / np.linalg.norm(v)
V = np.c_[unit(np.array([0.65, 0.70, 0.29])), unit(np.array([0.07, 0.99, 0.11]))]
smin = np.linalg.svd(V, compute_uv=False).min()
for _ in range(2000):
    eps = rng.uniform(0.0, 0.49)
    Dl = rng.normal(size=(3, 2)); Dl *= eps * smin / np.linalg.norm(Dl, 2)
    D = np.linalg.pinv(V + Dl) @ Dl
    worst4 = max(worst4, np.linalg.norm(D, 2) / (eps / (1 - eps)))
out["T4_norm_D_max_ratio(<=1)"] = worst4
out["sigma_min_reference_V"] = round(float(smin), 4)

for k, v in out.items():
    print(f"{k}: {v}")
