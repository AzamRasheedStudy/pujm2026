"""P2 numerical sanity checks for the generalized conformable fractional mask."""
import numpy as np
from math import gamma
from scipy.integrate import quad

rng = np.random.default_rng(2026)

def gl(alpha, K):
    g = np.empty(K + 1); g[0] = 1.0
    for k in range(1, K + 1):
        g[k] = (1 - (alpha + 1) / k) * g[k - 1]
    return g

def gtilde(alpha, K):
    g = gl(alpha, K).copy()
    g[K] = -g[:K].sum()          # Caputo end-point correction
    return g

def mask(alpha, lam, kappa, K, h=1.0, p=1):
    d = np.zeros(K + 1)
    if p == 1:
        d[0], d[1] = 1.0, -1.0
    else:
        d[0], d[1], d[2] = 1.5, -2.0, 0.5
    return kappa * d / h + lam * h ** (-alpha) * gtilde(alpha, K)

def apply_x(H, w, mode="edge"):
    """(M_x H)[i,j] = sum_k w_k H[i, j-k]"""
    K = len(w) - 1
    if mode == "periodic":
        return sum(w[k] * np.roll(H, k, axis=1) for k in range(K + 1))
    P = np.pad(H, ((0, 0), (K, 0)), mode="edge")
    n = H.shape[1]
    return sum(w[k] * P[:, K - k:K - k + n] for k in range(K + 1))

def apply_y(H, w, mode="edge"):
    return apply_x(H.T, w, mode).T

def grad_mag(H, w, mode="edge"):
    return np.hypot(apply_x(H, w, mode), apply_y(H, w, mode))

out = {}
alphas = np.linspace(0.05, 0.95, 19)
Ks = range(1, 13)

# C1: zero sum, ||g~||_1 = 2, ||w||_1 closed form (p=1, h=1)
zs, g1, w1 = 0.0, 0.0, 0.0
for a in alphas:
    for K in Ks:
        for lam in (0.0, 0.3, 1.0, 2.5):
            for kap in (0.2, 1.0, 3.0):
                w = mask(a, lam, kap, K)
                zs = max(zs, abs(w.sum()))
                g1 = max(g1, abs(np.abs(gtilde(a, K)).sum() - 2))
                w1 = max(w1, abs(np.abs(w).sum() - 2 * (kap + lam)))
out["zero_sum_max_abs"] = zs
out["gtilde_l1_minus_2_max_abs"] = g1
out["w_l1_minus_closed_form_max_abs"] = w1

# T1: ||w_hat||_inf <= ||w||_1 ; l_inf operator norm = ||w||_1 (sign test, replicate padding)
viol, linf_gap = 0, 0.0
for a in alphas:
    for K in (2, 4, 8):
        w = mask(a, 0.7, 1.0, K)
        what = np.abs(np.fft.fft(w, 4096)).max()
        viol += what > np.abs(w).sum() + 1e-12
        f = np.zeros(64); f[30 - np.arange(K + 1)] = np.sign(w)   # f(t-k) = sign(w_k) at t=30
        Mf = apply_x(f[None, :], w)[0]
        linf_gap = max(linf_gap, abs(Mf[30] - np.abs(w).sum()))
out["T1_violations"] = int(viol)
out["T1_linf_attained_gap"] = linf_gap

# L1: consistency order, f(t) = sin(2t) + 0.3 t^2, t = 1.7, L = 0.8
def Dcont(f1, t, alpha, lam, kap, L):
    val, _ = quad(lambda u: f1(t - u), 0, L, weight="alg", wvar=(-alpha, 0), limit=200)
    return kap * f1(t) + lam * val / gamma(1 - alpha)
f = lambda s: np.sin(2 * s) + 0.3 * s ** 2
f1 = lambda s: 2 * np.cos(2 * s) + 0.6 * s
t, L = 1.7, 0.8
orders = {}
for a in (0.3, 0.5, 0.8):
    errs, errs_centre = [], []
    for K in (10, 20, 40, 80, 160, 320):
        h = L / K
        w = mask(a, 1.0, 1.0, K, h=h)
        Mf = sum(w[k] * f(t - k * h) for k in range(K + 1))
        exact = Dcont(f1, t, a, 1.0, 1.0, L)
        errs.append(abs(Mf - exact))
        # earlier diagram: plain GL then projection onto the centre weight
        wc = 1.0 * np.r_[1, -1, np.zeros(K - 1)] / h + h ** (-a) * gl(a, K)
        wc[0] -= wc.sum()
        errs_centre.append(abs(sum(wc[k] * f(t - k * h) for k in range(K + 1)) - exact))
    slope = np.polyfit(np.log(L / np.array([10, 20, 40, 80, 160, 320])), np.log(errs), 1)[0]
    orders[a] = (round(float(slope), 3), float(errs[-1]), float(errs_centre[-1]))
out["L1_order_lasterr_centreerr"] = orders

# T2b: E||M eta||^2 = |Omega| sigma^2 ||w||_2^2 (periodic, along x)
a, K, sig = 0.5, 4, 0.1
w = mask(a, 0.8, 1.0, K)
sims = [np.sum(apply_x(rng.normal(0, sig, (64, 64)), w, "periodic") ** 2) for _ in range(4000)]
out["T2b_ratio_mc_over_theory"] = float(np.mean(sims) / (64 * 64 * sig ** 2 * np.sum(w ** 2)))

# T2a for G: ||G(H+eta)-G(H)||_2 <= sqrt2 ||w_hat||_inf ||eta||_2 (periodic)
worst = 0.0
for _ in range(200):
    H = rng.random((48, 48)); eta = rng.normal(0, 0.05, (48, 48))
    w = mask(rng.uniform(0.1, 0.9), rng.uniform(0, 2), rng.uniform(0.2, 2), rng.integers(1, 8))
    lhs = np.linalg.norm(grad_mag(H + eta, w, "periodic") - grad_mag(H, w, "periodic"))
    rhs = np.sqrt(2) * np.abs(np.fft.fft(w, 4096)).max() * np.linalg.norm(eta)
    worst = max(worst, lhs / rhs)
out["T2a_max_lhs_over_rhs"] = worst

# T3: ||w_a - w_b||_1 <= Lambda_K |a-b|, kappa = t*^(1-alpha), t* = K (=L at h=1)
def dmask_dalpha(alpha, lam, K, tstar):
    g = gl(alpha, K)
    dg = np.zeros(K + 1)
    for k in range(1, K + 1):
        dg[k] = -g[k] * sum(1.0 / (j - 1 - alpha) for j in range(1, k + 1))
    dgt = dg.copy(); dgt[K] = -dg[:K].sum()
    dkap = -np.log(tstar) * tstar ** (1 - alpha)
    d = np.zeros(K + 1); d[0], d[1] = 1, -1
    return dkap * d + lam * dgt
worst3 = 0.0
lo, hi = 0.2, 0.8
for K in (2, 4, 8):
    grid = np.linspace(lo, hi, 2001)
    Lam = max(np.abs(dmask_dalpha(g_, 1.0, K, K)).sum() for g_ in grid)
    for _ in range(300):
        x, y = rng.uniform(lo, hi, 2)
        wx = mask(x, 1.0, K ** (1 - x), K); wy = mask(y, 1.0, K ** (1 - y), K)
        worst3 = max(worst3, np.abs(wx - wy).sum() / (Lam * abs(x - y) + 1e-15))
    out[f"T3_Lambda_K{K}"] = round(float(Lam), 4)
out["T3_max_ratio"] = worst3
# finite-difference check of the derivative formula
x, K = 0.37, 6
fd = (mask(x + 1e-6, 1.0, K ** (1 - x - 1e-6), K) - mask(x - 1e-6, 1.0, K ** (1 - x + 1e-6), K)) / 2e-6
out["T3_derivative_formula_err"] = float(np.abs(fd - dmask_dalpha(x, 1.0, K, K)).max())

# T5: M(aH+b) = a MH, replicate padding
worst5 = 0.0
for _ in range(100):
    H = rng.random((40, 40)); A, B = rng.uniform(-3, 3), rng.uniform(-5, 5)
    w = mask(rng.uniform(0.1, 0.9), rng.uniform(0, 2), 1.0, rng.integers(1, 8))
    worst5 = max(worst5, np.abs(apply_x(A * H + B, w) - A * apply_x(H, w)).max())
out["T5_max_abs_residual"] = worst5

# T4: stain cross-talk, exact decomposition and bound
def unit(v): return v / np.linalg.norm(v)
V = np.c_[unit(np.array([0.65, 0.70, 0.29])), unit(np.array([0.07, 0.99, 0.11]))]   # H, E reference vectors
smin = np.linalg.svd(V, compute_uv=False).min()
worst4, dec = 0.0, 0.0
for _ in range(300):
    Hc, Ec = rng.gamma(2, 0.3, (40, 40)), rng.gamma(2, 0.2, (40, 40))
    C = np.vstack([Hc.ravel(), Ec.ravel()])
    OD = V @ C
    eps_t = rng.uniform(0.01, 0.4)
    Dl = rng.normal(size=(3, 2)); Dl *= eps_t * smin / np.linalg.norm(Dl, 2)
    Vh = V + Dl
    Ch = np.linalg.pinv(Vh) @ OD
    Hh = Ch[0].reshape(40, 40)
    Dm = np.linalg.pinv(Vh) @ Dl
    dec = max(dec, np.abs(Hh - ((1 - Dm[0, 0]) * Hc - Dm[0, 1] * Ec)).max())
    w = mask(0.5, 1.0, 1.0, 4)
    lhs = np.linalg.norm(grad_mag(Hh, w, "periodic") / abs(1 - Dm[0, 0]) - grad_mag(Hc, w, "periodic"))
    eps = np.linalg.norm(Dl, 2) / smin
    rhs = eps / (1 - 2 * eps) * np.sqrt(2) * np.abs(np.fft.fft(w, 4096)).max() * np.linalg.norm(Ec)
    worst4 = max(worst4, lhs / rhs)
out["T4_decomposition_max_abs"] = dec
out["T4_max_lhs_over_rhs"] = worst4

for k, v in out.items():
    print(f"{k}: {v}")
