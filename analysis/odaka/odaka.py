"""Reproduce Odaka & Fukugita, Nucl. Phys. B220 (1983) 471 with core/mft_fast.py.

    python odaka.py <MFT_Calcs/core> <outdir>

Conventions (checked in reconcile/REPORT.md):
  their W(beta, gamma, K, H) = -F/d of mft_fast with h = 2K, k = 2H,
  fF = cos(2 pi n/N), fA = cos(4 pi n/N).
  Fig. 1 plots Var(cos theta) = (1+u)/2 - t^2  (= their eq.(10) mu / 4).
  Fig. 2 plots C/gamma^2 = d(u^4)/d gamma = 4 u^3 du/dgamma.
Branch II ("higher-order" transition) is located two ways:
  kink  : maximum over gamma of -d^2 ln(mu)/d gamma^2 (where the log-mu slope breaks),
  C     : maximum over gamma of 4 u^3 du/dgamma.
All gamma derivatives are analytic (Group.derivs), never differences across a branch switch.
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, sys.argv[1])
from mft_fast import Group
from scipy.special import logsumexp
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
PAPER = json.load(open(HERE / "reconcile/data/paper_digitized.json"))
PLINES = json.load(open(HERE / "reconcile/data/paper_lines.json"))

INK, INK2, GRID, PAP = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#9a9a9a"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.8})


def var_cos_stable(g, h, k, D):
    """Var(cos theta) = Var(fF) = mu/4 and its analytic gamma derivative, from centred moments.
    (1 + u - 2t^2 cancels catastrophically deep in the ordered phase, where mu ~ 1e-9.)"""
    a = g.lw + np.multiply.outer(h, g.fF) + np.multiply.outer(k, g.fA)
    p = np.exp(a - logsumexp(a, axis=-1)[..., None])
    dF = g.fF - (p @ g.fF)[..., None]
    dA = g.fA - (p @ g.fA)[..., None]
    v = (p * dF**2).sum(-1)
    w = dF**2 - v[..., None]
    dv = (p * w * dF).sum(-1) * D["dh_dgamma"] + (p * w * dA).sum(-1) * D["dk_dgamma"]
    return v, dv


# ---------------- first-order lines -------------------------------------------------------
def bisect_segment(g, p0, p1, x0, x1, iters=45):
    """Bisect on F(branch from p0) - F(branch from p1) along the segment p0 -> p1."""
    s0, s1 = np.zeros(len(p0[0])), np.ones(len(p0[0]))
    (h0, k0), (h1, k1) = [np.array(v, float) for v in x0], [np.array(v, float) for v in x1]
    for _ in range(iters):
        sm = 0.5 * (s0 + s1)
        b, ga = p0[0] + sm * (p1[0] - p0[0]), p0[1] + sm * (p1[1] - p0[1])
        ha, ka, Fa, oka = g.newton(h0, k0, b, ga, iters=30)
        hb, kb, Fb, okb = g.newton(h1, k1, b, ga, iters=30)
        Fa, Fb = np.where(oka, Fa, np.inf), np.where(okb, Fb, np.inf)
        left = Fa <= Fb
        s0, s1 = np.where(left, sm, s0), np.where(left, s1, sm)
        h0, k0 = np.where(left, ha, h0), np.where(left, ka, k0)
        h1, k1 = np.where(~left, hb, h1), np.where(~left, kb, k1)
    s = 0.5 * (s0 + s1)
    h0, k0 = g.canonical(h0, k0); h1, k1 = g.canonical(h1, k1)
    return p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1]), np.c_[h0, k0, h1, k1]


def first_order_points(g, R):
    """Neighbouring grid points on different (canonical) branches, bisected along both axes.
    'Jumps' whose two sides converge to the same state are continuous and dropped."""
    pts = []
    for ax in (0, 1):
        sl0 = (slice(None), slice(None, -1)) if ax == 1 else (slice(None, -1), slice(None))
        sl1 = (slice(None), slice(1, None)) if ax == 1 else (slice(1, None), slice(None))
        B0, G0, H0, K0 = (R[q][sl0].ravel() for q in ("beta", "gamma", "h", "k"))
        B1, G1, H1, K1 = (R[q][sl1].ravel() for q in ("beta", "gamma", "h", "k"))
        cand = np.abs(H0 - H1) + np.abs(K0 - K1) > 0.05
        B0, G0, H0, K0, B1, G1, H1, K1 = (x[cand] for x in (B0, G0, H0, K0, B1, G1, H1, K1))
        if not len(B0):
            continue
        hc, kc, Fc, ok = g.newton(H0, K0, B1, G1)
        hc, kc = g.canonical(hc, kc)
        m = ~ok | (np.abs(hc - H1) + np.abs(kc - K1) > 1e-4)
        if m.any():
            b, ga, X = bisect_segment(g, (B0[m], G0[m]), (B1[m], G1[m]), (H0[m], K0[m]), (H1[m], K1[m]))
            same = np.abs(X[:, 0] - X[:, 2]) + np.abs(X[:, 1] - X[:, 3]) < 1e-3
            pts.append(np.c_[b, ga][~same])
    return np.vstack(pts) if pts else np.zeros((0, 2))


# ---------------- branch II along gamma at fixed beta --------------------------------------
def along_gamma(g, beta, gammas):
    """Global minimum along gamma plus analytic derivatives and the two branch-II quantities."""
    R = g.solve([beta], gammas)
    h, k = R["h"][0], R["k"][0]
    D = g.derivs(h, k, np.full_like(gammas, beta), gammas)
    t, u = D["t"], D["u"]
    C = 4 * u**3 * D["du_dgamma"]
    v, dv = var_cos_stable(g, h, k, D)
    L1 = dv / v                                         # d ln mu / d gamma (analytic)
    kink = -np.gradient(L1, gammas)                     # -d^2 ln mu / d gamma^2 (smooth within a branch)
    jump = np.abs(np.diff(t)) + np.abs(np.diff(u)) > 0.01
    near = np.zeros(len(gammas), bool)
    for s in range(4):                                  # pad 4 points either side of a jump
        near[s + 1:] |= jump[:len(jump) - s]
        near[:len(near) - 1 - s] |= jump[s:]
    return dict(gamma=gammas, h=h, k=k, t=t, u=u, C=C, kink=kink, near_jump=near, var=v)


def ridge(A, key, fo_gammas=(), excl=0.04, tmin=0.3):
    """Largest interior local maximum of A[key] in the ordered/Coulomb region (t > tmin),
    away from first-order jumps (padding and +-excl of a bisected first-order gamma)."""
    q, gam = A[key].copy(), A["gamma"]
    bad = A["near_jump"] | (A["t"] < tmin)
    for gc in fo_gammas:
        bad |= np.abs(gam - gc) < excl
    q[bad] = -np.inf
    i = np.flatnonzero((q[1:-1] > q[:-2]) & (q[1:-1] >= q[2:]) & np.isfinite(q[1:-1])) + 1
    if not len(i):
        return None
    j = i[np.argmax(q[i])]
    y0, y1, y2 = q[j - 1], q[j], q[j + 1]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if np.isfinite(den) and den != 0 else 0.0
    return float(gam[j] + off * (gam[1] - gam[0])), float(y1)


def all_ridges(A, key, fo_gammas=(), excl=0.04, tmin=0.3):
    """All interior local maxima (gamma, height) of A[key], same masking as ridge()."""
    q, gam = A[key].copy(), A["gamma"]
    bad = A["near_jump"] | (A["t"] < tmin)
    for gc in fo_gammas:
        bad |= np.abs(gam - gc) < excl
    q[bad] = -np.inf
    i = np.flatnonzero((q[1:-1] > q[:-2]) & (q[1:-1] >= q[2:]) & np.isfinite(q[1:-1])) + 1
    return [(float(gam[j]), float(q[j])) for j in i]


def track(betas, maxima, fos, max_jump=0.05, meet=0.06):
    """Follow the branch-II ridge from the largest beta downward: start from the tallest maximum
    at betas[-1], then take the maximum nearest in gamma; stop when none is within max_jump.
    (A separate ridge hugs the diagonal first-order line inside the ordered phase; it is not
    connected to branch II and is not followed.)"""
    out = []
    cur = None
    for b, m, fo in zip(betas[::-1], maxima[::-1], fos[::-1]):
        if not m:
            if cur is not None: break
            continue
        if cur is None:
            cur = max(m, key=lambda x: x[1])[0]
        else:
            g_near = min(m, key=lambda x: abs(x[0] - cur))[0]
            if abs(g_near - cur) > max_jump: break
            cur = g_near
        if len(fo) and np.min(np.abs(np.asarray(fo) - cur)) < meet:
            break                       # the ridge has reached a first-order line (triple point)
        out.append((b, cur))
    return np.array(out[::-1]) if out else np.zeros((0, 2))


def fo_gammas_at(g, beta, gammas):
    P = first_order_points(g, g.solve([beta - 1e-7, beta], gammas))
    return np.unique(np.round(P[:, 1], 5)) if len(P) else np.array([])


# ---------------- branch II on the Wilson axis ----------------------------------------------
def wilson_axis_branchII(g, betas, dg=2e-3):
    """beta where the kink ridge / C ridge crosses gamma = 0: Q'(0) = 0 with Q''(0) < 0,
    on the global-min branch at gamma=0 continued by Newton to gamma = 0 +- 2 dg."""
    R = g.solve(betas, [0.0])
    offs = np.arange(-2, 3) * dg
    B = np.repeat(betas[:, None], 5, 1); Gm = np.tile(offs, (len(betas), 1))
    h, k, F, ok = g.newton(np.repeat(R["h"][:, :1], 5, 1), np.repeat(R["k"][:, :1], 5, 1), B, Gm)
    D = g.derivs(h, k, B, Gm)
    ordered = D["t"][:, 2] > 0.3
    v, dv = var_cos_stable(g, h, k, D)
    L1 = dv / v
    C = 4 * D["u"]**3 * D["du_dgamma"]
    Qk = -(L1[:, 3] - L1[:, 1]) / (2 * dg)              # kink height, to reject rounding-noise roots
    out = {}
    # Q = -L1'  ->  Q' = -L1'', Q'' = -L1'''
    q1 = -(L1[:, 3] - 2 * L1[:, 2] + L1[:, 1]) / dg**2
    q2 = -(L1[:, 4] - 2 * L1[:, 3] + 2 * L1[:, 1] - L1[:, 0]) / (2 * dg**3)
    out["kink"] = (q1, q2, Qk > 0.1)
    out["C"] = ((C[:, 3] - C[:, 1]) / (2 * dg), (C[:, 3] - 2 * C[:, 2] + C[:, 1]) / dg**2, np.ones(len(betas), bool))
    res, allroots = {}, {}
    for name, (d1, d2, big) in out.items():
        d1 = np.where(ordered & ok.all(1) & big, d1, np.nan)
        r = []
        for i in range(len(betas) - 1):
            if np.isfinite(d1[i]) and np.isfinite(d1[i + 1]) and d1[i] > 0 >= d1[i + 1] and d2[i] + d2[i + 1] < 0:
                r.append(float(betas[i] + (betas[i + 1] - betas[i]) * d1[i] / (d1[i] - d1[i + 1])))
        allroots[name] = r
        # kink: N >= 11 has a second, low-beta kink ridge hugging the first-order line inside the
        # Coulomb phase; branch II is the ridge that continues to large beta -> last root.
        # C ridge: first root (it becomes broad and unreliable for N >= 13).
        res[name] = (r[-1] if name == "kink" else r[0]) if r else None
    res["all_roots"] = allroots
    return res


results = {}

# ---------------- Fig. 3 ---------------------------------------------------------------------
Ns = list(range(2, 17))
bc1, bk, bC = {}, {}, {}
for N in Ns:
    g = Group(f"Z{N}")
    R = g.solve(np.linspace(0.05, 3.0, 600), [0.0])
    P = first_order_points(g, R)
    bc1[N] = float(P[:, 0].min()) if len(P) else None
    if N >= 5:
        w = wilson_axis_branchII(g, np.linspace(0.3, 7.0, 2681))
        bk[N], bC[N] = w["kink"], w["C"]
        results.setdefault("fig3_all_roots", {})[N] = w["all_roots"]
results["fig3"] = {"branchI": bc1, "branchII_kink": bk, "branchII_C": bC}

fig, ax = plt.subplots(figsize=(5.4, 4.2))
pI, pII = PAPER["fig3_branchI"], PAPER["fig3_branchII"]
ax.plot([pI[n] for n in pI], [int(n) for n in pI], "o", mfc="none", mec=PAP, ms=6, mew=1.2, label="paper Fig. 3 (digitized)")
ax.plot([pII[n] for n in pII], [int(n) for n in pII], "o", mfc="none", mec=PAP, ms=6, mew=1.2)
ax.plot([bc1[n] for n in Ns], Ns, "-", color=S1, label="ours: I (first order)")
nk = [n for n in bk if bk[n]]; ax.plot([bk[n] for n in nk], nk, "-", color=S2, label="ours: II (ln μ kink)")
nc = [n for n in bC if bC[n] and n <= 12]; ax.plot([bC[n] for n in nc], nc, "--", color=S3, lw=1.3, label="ours: II (C ridge)")
nn = np.linspace(5, 16, 50)
ax.plot(0.02 * nn**2 + 0.49, nn, ":", color=INK, lw=1.2, label="paper eq. (14): 0.02N²+0.49")
ax.set_xlabel("β"); ax.set_ylabel("N"); ax.set_xlim(0, 3.6); ax.set_ylim(1, 15)
ax.set_title("Z_N transitions on the Wilson axis (γ = 0)", color=INK, fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig3_ours.png", dpi=150); plt.close(fig)

TRACK = {}
g6 = Group("Z6")
# ---------------- Fig. 4: phase diagrams -----------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(12, 4.0))
results["fig4"] = {}
for ax, N, pk, (glo, ghi) in zip(axs, [4, 6, 8], ["4a", "4b", "4c"], [(-0.85, 0.85), (-0.74, 0.94), (-0.25, 1.42)]):
    g = Group(f"Z{N}")
    betas, gammas = np.linspace(0.0, 2.0, 201), np.linspace(glo, ghi, int(round((ghi - glo) / 0.01)) + 1)
    R = g.solve(betas, gammas)
    P = first_order_points(g, R)
    for key, arr in PLINES[pk].items():
        a = np.array(arr)
        ax.plot(a[:, 0], a[:, 1], ".", color=PAP, ms=1.5, zorder=1)
    ax.plot(P[:, 0], P[:, 1], ".", color=S2, ms=2.2, zorder=3)
    hg = np.linspace(glo, ghi, int(round((ghi - glo) / 0.001)) + 1)
    tb = np.linspace(0.3, 2.0, 69)
    mk, mc, fos = [], [], []
    for b in tb:
        A = along_gamma(g, b, hg)
        fo = P[np.abs(P[:, 0] - b) < 0.02, 1] if len(P) else []
        mk.append(all_ridges(A, "kink", fo)); mc.append(all_ridges(A, "C", fo)); fos.append(fo)
    TK, TC = track(tb, mk, fos), track(tb, mc, fos)
    ax.plot(TK[:, 0], TK[:, 1], "x", color=S1, ms=3.5, mew=1, zorder=4)
    ax.plot(TC[:, 0], TC[:, 1], "+", color=S3, ms=4, mew=1, zorder=4)
    TRACK[N] = (TK, TC)
    results["fig4"][f"Z{N}"] = {"n_first_order_pts": int(len(P)), "branchII_kink(beta,gamma)": TK.round(4).tolist(),
                                "branchII_C(beta,gamma)": TC.round(4).tolist(),
                                "first_order(beta,gamma)": P[np.argsort(P[:, 0])][::5].round(4).tolist()}
    ax.set_xlim(0, 2.0); ax.set_ylim(glo, ghi); ax.set_xlabel("β"); ax.set_ylabel("γ")
    ax.set_title(f"Z{N}", color=INK, fontsize=10, loc="left")
axs[0].plot([], [], ".", color=PAP, ms=6, label="paper Fig. 4 (digitized)")
axs[0].plot([], [], ".", color=S2, ms=6, label="ours: first order")
axs[0].plot([], [], "x", color=S1, label="ours: II (ln μ kink)")
axs[0].plot([], [], "+", color=S3, label="ours: II (C ridge)")
axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "fig4_ours.png", dpi=150)
rend = fig.canvas.get_renderer()
for i, ax in enumerate(axs):                    # single panels, for side-by-side comparisons
    ext = ax.get_tightbbox(rend).transformed(fig.dpi_scale_trans.inverted()).expanded(1.03, 1.03)
    fig.savefig(OUT / f"fig4{'abc'[i]}_ours.png", dpi=150, bbox_inches=ext)
plt.close(fig)

# ---------------- Fig. 1: Z6 Var(cos) ---------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.6), sharey=True)
results["fig1_Z6"] = {}
for ax, b, (lo, hi) in zip(axs, [1.0, 1.3, 1.4], [(-0.15, 0.9), (-0.6, 0.85), (-0.9, 0.88)]):
    gam = np.linspace(lo, hi, 2101)
    A = along_gamma(g6, b, gam)
    fo = fo_gammas_at(g6, b, gam[::3])
    v = A["var"].copy()
    jj = np.flatnonzero(np.abs(np.diff(A["t"])) > 0.02)
    v[jj] = np.nan                                      # break the line at first-order jumps
    ax.semilogy(gam, v, color=INK)
    for gc in fo:
        ax.axvline(gc, color=S2, lw=1, ls="--")
    # branch II exists only where the tracked Fig. 4 ridge exists (Z6: beta >~ 1.15)
    TK, TC = TRACK[6]
    rk = ridge(A, "kink", fo) if len(TK) and b >= TK[0, 0] else None
    rc = ridge(A, "C", fo) if len(TC) and b >= TC[0, 0] else None
    if rk: ax.axvline(rk[0], color=S1, lw=1, ls="--")
    if rc: ax.axvline(rc[0], color=S3, lw=1, ls=":")
    results["fig1_Z6"][b] = {"gamma_c1": fo.round(4).tolist(), "gamma_c2_kink": rk and round(rk[0], 4),
                             "gamma_c2_C": rc and round(rc[0], 4),
                             "var_at_gamma0": float(np.interp(0, gam, A["var"]))}
    ax.set_ylim(3e-6, 1); ax.set_xlim(lo, hi); ax.set_xlabel("γ")
    ax.set_title(f"β = {b}", color=INK, fontsize=10, loc="left")
axs[0].set_ylabel("Var(cos θ) = μ/4")
axs[2].plot([], [], color=S2, lw=1, ls="--", label="γ_c1 (first order)")
axs[2].plot([], [], color=S1, lw=1, ls="--", label="γ_c2 (ln μ kink)")
axs[2].plot([], [], color=S3, lw=1, ls=":", label="γ_c2 (C ridge)")
axs[2].legend(frameon=False, fontsize=7.5, loc="lower left")
fig.suptitle("Z6 fluctuation order parameter", x=0.01, ha="left", color=INK, fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig1_ours.png", dpi=150); plt.close(fig)

# ---------------- Fig. 2: Z6 specific heat at beta = 1.4 --------------------------------------
gam = np.linspace(-0.7, 0.4, 4401)
A = along_gamma(g6, 1.4, gam)
rc = ridge(A, "C")
results["fig2_Z6_beta1.4"] = {"peak_gamma": round(rc[0], 4), "peak_C": round(rc[1], 4)}
fig, ax = plt.subplots(figsize=(4.8, 4.0))
ax.plot(gam, A["C"], color=INK, label="ours: 4u³ du/dγ")
F2 = PAPER["fig2_Z6_beta1.4_C_over_gamma2"]
ax.errorbar(F2["gamma"], 0.5 * (np.array(F2["lo"]) + np.array(F2["hi"])),
            yerr=0.5 * (np.array(F2["hi"]) - np.array(F2["lo"])) + 0.01, fmt="o", mfc="none", mec=S2, ecolor=S2,
            ms=5, label="paper Fig. 2 (digitized)")
ax.axvspan(*F2["peak_gamma_range"], color=S2, alpha=0.12, lw=0, label="paper peak (off-scale)")
ax.set_xlim(-0.7, 0.4); ax.set_ylim(0, 2.5)
ax.set_xlabel("γ"); ax.set_ylabel("C/γ²")
ax.set_title("Z6 specific heat, β = 1.4", color=INK, fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT / "fig2_ours.png", dpi=150); plt.close(fig)

json.dump(results, open(OUT / "results.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in results.items() if k != "fig4"}, indent=1, default=float))
