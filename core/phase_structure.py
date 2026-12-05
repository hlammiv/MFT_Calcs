"""Phase-structure tools on top of mft_fast: confirmed first-order lines and the point where a
continuous (branch II) ridge leaves a first-order line.

Why this exists
---------------
In mean field only first-order transitions are true singularities. The "second transition"
(branch II, the Coulomb-like crossover) is a ridge of a fluctuation measure on a single smooth
branch, so where it meets a first-order line is fixed only once the ridge is defined. Measured
on the global minimum the ridge fades into the jump before reaching the line, which is why
extrapolations and peak-separation rules disagree by several units in beta.

Here the ordered branch is followed *through* the first-order line into its metastable region
(warm-started Newton, up to the spinodal). The ridge then exists on both sides of the line, and
the triple point is the beta at which ridge(beta) - line(beta) changes sign: a 1D root solve,
no extrapolation and no grid-resolution threshold.

Ridge definitions (both reported; their difference is the definitional uncertainty):
  kink : maximum over gamma of -d^2 ln Var(fF) / d gamma^2, Var from centred moments
  C    : maximum over gamma of C/gamma^2 = 4 u^3 du/dgamma

A first-order point is accepted only if two non-equivalent local minima coexist at both ends of
the final bisection bracket (Group.boundaries). Jumps between symmetry copies of one vacuum, and
steep continuous changes, are rejected, which removes the spurious lines a threshold on jumps in
h, k, t or u produces.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


def first_order_along_gamma(g, beta, gammas):
    """Confirmed first-order gammas at fixed beta (kind 1 rows of Group.boundaries), with the
    global-minimum scan R."""
    R = g.solve([beta], gammas)
    L = g.boundaries(R)
    L = L[L[:, 2] == 1] if len(L) else L
    return np.sort(L[:, 1]) if len(L) else np.zeros(0), R


def ridge_criteria(g, h, k, beta, gammas):
    """kink and C along a branch (h, k)(gamma) at fixed beta. Analytic first derivatives; the
    kink takes one numerical derivative of the analytic d ln Var / d gamma."""
    D = g.derivs(h, k, np.full_like(gammas, beta), gammas)
    a = g.lw + np.multiply.outer(h, g.fF) + np.multiply.outer(k, g.fA)
    p = np.exp(a - logsumexp(a, axis=-1)[..., None])
    dF = g.fF - (p @ g.fF)[..., None]
    dA = g.fA - (p @ g.fA)[..., None]
    v = (p * dF**2).sum(-1)
    w = dF**2 - v[..., None]
    dv = (p * w * dF).sum(-1) * D["dh_dgamma"] + (p * w * dA).sum(-1) * D["dk_dgamma"]
    return dict(C=4 * D["u"]**3 * D["du_dgamma"],
                kink=-np.gradient(dv / np.maximum(v, 1e-300), gammas), t=D["t"], u=D["u"])


def follow_branch(g, h, k, beta, gammas):
    """Warm-started Newton along gammas. Stops where the branch stops being a local minimum
    (spinodal) or jumps. Returns the gammas reached and (h, k) on them."""
    H, K = [], []
    for x in gammas:
        h1, k1, _, good = g.newton(np.array([h]), np.array([k]), np.array([beta]), np.array([x]), iters=60)
        if not good[0] or abs(h1[0] - h) + abs(k1[0] - k) > 0.5 * (1 + abs(h) + abs(k)):
            break
        h, k = h1[0], k1[0]
        H.append(h)
        K.append(k)
    n = len(H)
    return np.asarray(gammas)[:n], np.array(H), np.array(K)


def _peak(x, q, j):
    y0, y1, y2 = q[j - 1], q[j], q[j + 1]
    den = y0 - 2 * y1 + y2
    return x[j] + (0.5 * (y0 - y2) / den if np.isfinite(den) and den < 0 else 0.0) * (x[1] - x[0])


def ridge_minus_line(g, beta, key, gamma_range, span, n=3001, n_line=1601):
    """Signed distance in gamma from the topmost first-order line to the main ridge of `key`
    on the ordered branch, followed `span` either side of the line. Negative: the ridge lies in
    the metastable continuation (below the triple point). Returns (delta, info)."""
    lines, R = first_order_along_gamma(g, beta, np.linspace(*gamma_range, n_line))
    if not len(lines):
        return np.nan, {}
    gl = lines[-1]
    gam = R["gamma"][0]
    j = min(np.searchsorted(gam, gl) + 1, len(gam) - 1)
    h, k = R["h"][0, j], R["k"][0, j]
    dn = follow_branch(g, h, k, beta, np.linspace(gl + 1e-6, gl - span, n // 2))
    up = follow_branch(g, h, k, beta, np.linspace(gl + 1e-6, gl + span, n // 2))
    x = np.r_[dn[0][::-1], up[0][1:]]
    H = np.r_[dn[1][::-1], up[1][1:]]
    K = np.r_[dn[2][::-1], up[2][1:]]
    if len(x) < 10:
        return np.nan, dict(line=gl)
    q = ridge_criteria(g, H, K, beta, x)[key]
    hit_spinodal = len(dn[0]) < n // 2
    q[: 25 if hit_spinodal else 3] = -np.inf  # C and the kink diverge at a spinodal
    q[-3:] = -np.inf
    i = np.flatnonzero((q[1:-1] > q[:-2]) & (q[1:-1] >= q[2:])) + 1
    if not len(i):
        return np.nan, dict(line=gl)
    jm = i[np.argmax(q[i])]
    r = _peak(x, q, jm)
    return r - gl, dict(line=float(gl), ridge=float(r), height=float(q[jm]), spinodal=float(x[0]))


def ridge_triple_point(g, key, beta_range, gamma_range, span, nb=16, xtol=2e-3):
    """Triple point where the `key` ridge meets the topmost first-order line: first sign change
    (- to +) of ridge_minus_line on a beta scan, refined with brentq.
    Returns dict(beta, gamma, scan) or dict(beta=None, scan)."""
    bs = np.linspace(*beta_range, nb)
    ds = [ridge_minus_line(g, b, key, gamma_range, span)[0] for b in bs]
    for a, c, da, dc in zip(bs[:-1], bs[1:], ds[:-1], ds[1:]):
        if np.isfinite(da) and np.isfinite(dc) and da < 0 < dc:
            bt = brentq(lambda b: ridge_minus_line(g, b, key, gamma_range, span)[0], a, c, xtol=xtol)
            info = ridge_minus_line(g, bt, key, gamma_range, span)[1]
            return dict(beta=float(bt), gamma=info.get("line"), scan=list(zip(bs.tolist(), ds)))
    return dict(beta=None, gamma=None, scan=list(zip(bs.tolist(), ds)))
