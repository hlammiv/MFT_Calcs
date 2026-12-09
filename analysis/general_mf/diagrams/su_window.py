"""Where a discrete subgroup of SU(2) or SU(3) still behaves like the continuous group, in the mean field:
the counterpart for SU(N) of the Z_N Coulomb region (coulomb.py, Fig. 6 of the paper).

Criterion (Alessandrini, NPB 215 (1983) 337, written for a general group G in a continuous group K).
Average the mean-field link weight w(g) = exp[h Re chi_F/n_F + k chi_A/n_A] over G and over K (Haar):

    A(h, k) = <w>_G / <w>_K - 1 = sum over irreps R != 1 of K of  m_R(G) <chi_R>_w / <1>_w,

with m_R(G) the number of G-invariant vectors in R. A is the weight of the K-irreps that G cannot tell
apart from the identity (aliasing). For Z_N in U(1), A = 2 c_N/c_0 + ..., so A < 1/d is Alessandrini's
c_N/c_0 < 1/(2d); this reproduces coulomb.py exactly (Z6, Z8, Z12 at gamma = 0: 1.525, 2.641, 5.841).
The region is drawn where the general mean field is in the ordered phase that contains large beta at
gamma = 0, and A < 1/d.

Only SU(2) and SU(3) subgroups: for them chi_A = |chi_F|^2 - 1 was checked element by element, so the
gamma term is the adjoint of SU(N). For the SU(4) subgroups the gamma terms are single irreps of each
group, and groups.json stores only real parts of characters, so the continuous counterpart is not fixed.

    python su_window.py        # figures/panels/su_window.{png,pdf}, results/su_window.json
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2] / "core"))
import mft_fast as mf  # noqa: E402

D = 4
BASES = ["BT_adj0", "BO_adj0", "BI_adj0", None, "S108_adj0", "S216_adj0", "S648_adj0", "S1080_adj0"]
# Wilson-axis freezing couplings from Monte Carlo: Alexandru:2019nsa (SU(2) groups, S1080 3.935(5)),
# Bhanot:1981xp (S1080 3.58(2)); the SU(3) subgroups S108, S216, S648 as in the paper's SU(3) table.
BETA_F = {"BT": [2.24], "BO": [3.26], "BI": [5.82], "S108": [2.52], "S216": [3.18], "S648": [3.80],
          "S1080": [3.58, 3.935]}


def log_mean_w(lw, fF, fA, h, k, chunk=4000):
    """log of the normalized average of exp(h fF + k fA) over classes with log weights lw."""
    lw = lw - logsumexp(lw)
    h, k = np.ravel(h), np.ravel(k)
    out = np.empty(len(h))
    for a in range(0, len(h), chunk):
        out[a:a + chunk] = logsumexp(lw[None, :] + h[a:a + chunk, None] * fF + k[a:a + chunk, None] * fA, axis=1)
    return out


def aliasing(g, cont, h, k):
    sh = np.shape(h)
    r = log_mean_w(g.lw, g.fF, g.fA, h, k) - log_mean_w(cont.lw, cont.fF, cont.fA, h, k)
    return np.expm1(np.clip(r, None, 50)).reshape(sh)


def window_map(name, cont, bb, gg):
    g = mf.Group(name)
    R = g.solve(bb, gg)
    return R, aliasing(g, cont, R["h"], R["k"])


def edges_gamma0(name, cont, bmax=16.0, nb=1600):
    g = mf.Group(name)
    bb = np.linspace(0.05, bmax, nb)
    R = g.solve(bb, np.array([0.0]))
    t, a = R["t"][:, 0], aliasing(g, cont, R["h"][:, 0], R["k"][:, 0])
    o = np.flatnonzero(t > 0.3)
    if not len(o):
        return None, None
    up = [i for i in o if a[i] >= 1 / D]
    return float(bb[o[0]]), float(bb[up[0]]) if up else None


def draw_window(ax, name, cont, Dg, nb=200, ng=160):
    bb = np.linspace(Dg.bs[0], Dg.bs[-1], nb); gg = np.linspace(min(Dg.gs), max(Dg.gs), ng)
    R, A = window_map(name, cont, bb, gg)
    C = (R["t"] > 0.3) & (A < 1 / D)
    if Dg.trace and "cells" in Dg.trace:
        bf, gf, NF = Dg.fine_names()
        ii = np.abs(bf[:, None] - bb[None, :]).argmin(0); jj = np.abs(gf[:, None] - gg[None, :]).argmin(0)
        O = NF[np.ix_(ii, jj)] == "ordered"
    else:
        ii = np.abs(Dg.bs[:, None] - bb[None, :]).argmin(0); jj = np.abs(Dg.gs[:, None] - gg[None, :]).argmin(0)
        O = Dg.N[np.ix_(ii, jj)] == "ordered"
    from scipy import ndimage
    j0 = np.abs(gg).argmin()
    lab, _ = ndimage.label(O)
    main = lab[-1, j0] if lab[-1, j0] else lab[-1, -1]
    Cm = C & (lab == main) if main else C & O
    lab, n = ndimage.label(Cm)
    for c in range(1, n + 1):            # drop specks smaller than a few cells
        if (lab == c).sum() < 6:
            Cm[lab == c] = False
    if Cm.any():
        ax.contourf(bb, gg, Cm.T.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=3)
        ax.contour(bb, gg, Cm.T.astype(float), levels=[0.5], colors="#1a9850", linewidths=1.2, zorder=4)
    return Cm, bb, gg


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import postprocess as pp
    import accuracy as acc
    conts = {"SU2": acc.Quad("SU2"), "SU3": acc.Quad("SU3")}
    fig, axs = plt.subplots(2, 4, figsize=(12.0, 5.0)); axs = axs.ravel()
    table, letter, hand, seen = {}, 0, [], set()
    for ax, base in zip(axs, BASES):
        if base is None:
            ax.axis("off"); legax = ax; continue
        name = base.replace("_adj0", "")
        cont = conts["SU2" if name in ("BT", "BO", "BI") else "SU3"]
        Dg = pp.Diagram(base)
        for h in Dg.draw(ax, ms=3):
            if h.get_label() not in seen:
                seen.add(h.get_label()); hand.append(h)
        Cm, bb, gg = draw_window(ax, name, cont, Dg)
        for bf_ in BETA_F[name]:
            ax.plot(bf_, 0, marker="v", ms=7, color="#d95f02", mec="k", mew=0.6, zorder=6, clip_on=False)
        e = edges_gamma0(name, cont)
        cols = np.flatnonzero(Cm.any(1))
        table[name] = dict(gamma0_order=e[0], gamma0_freeze=e[1], mc_beta_f=BETA_F[name],
                           window_beta=[float(bb[cols[0]]), float(bb[cols[-1]])] if len(cols) else None,
                           window_gamma=[float(gg[np.flatnonzero(Cm.any(0))[0]]), float(gg[np.flatnonzero(Cm.any(0))[-1]])] if len(cols) else None)
        ax.set_title(f"({chr(97 + letter)}) " + Dg.title(), fontsize=8); letter += 1
        ax.tick_params(labelsize=6.5); ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
        print(name, table[name], flush=True)
    phases = [h for h in hand if h.__class__.__name__ == "Patch"]
    rest = [h for h in hand if h not in phases]
    extra = [Patch(facecolor="none", edgecolor="#1a9850", hatch="////", label="continuum-like (aliasing $<1/d$)"),
             Line2D([], [], marker="v", ls="", color="#d95f02", mec="k", ms=7, label=r"MC freezing $\beta_f$ ($\gamma=0$)")]
    legax.legend(handles=phases + rest + extra, loc="center", fontsize=6.5, frameon=False)
    fig.tight_layout()
    out = HERE / "figures" / "panels"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "su_window.png", dpi=200); fig.savefig(out / "su_window.pdf"); plt.close(fig)
    json.dump(dict(criterion="<w>_G/<w>_SU(N) - 1 < 1/d (Alessandrini for general G); ordered phase", groups=table),
              open(HERE / "results" / "su_window.json", "w"), indent=1)


if __name__ == "__main__":
    main()
