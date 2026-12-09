"""Coulomb region of Z_N in the (beta, gamma) plane from the mean field, by Alessandrini's criterion
(Nucl. Phys. B215 (1983) 337): in the ordered phase, the Z_N theory behaves as U(1) (Coulomb phase) when
the discreteness of the group is invisible to the mean-field link distribution, i.e. when the N-th
harmonic of the U(1) distribution with the same sources is small,

    c_N / c_0 < 1/(2d),   c_m(h, k) = int dtheta exp(h cos theta + k cos 2theta) cos(m theta),

with (h, k) the class-ansatz mean fields. At gamma = 0 the upper edge of this window reproduces the
Monte Carlo beta_c2 of Z_N (N = 6..12) to 2-5%, much better than the kink of the class ansatz.

    python coulomb.py             # figures/panels/zn_coulomb.{png,pdf}, results/coulomb.json

The Coulomb region is drawn (hatched) where the general mean field is in the ordered (class) phase;
in the non-class region the criterion is not defined and nothing is drawn.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2] / "core"))
import diagram as dg  # noqa: E402

D = 4
TH = np.linspace(0, np.pi, 4001)


def harmonic_ratio(h, k, N):
    """c_N / c_0 for arrays h, k (Simpson-free trapezoid on a fine grid; the integrand is smooth)."""
    h, k = np.asarray(h, float), np.asarray(k, float)
    e = np.exp(h[..., None] * np.cos(TH) + k[..., None] * np.cos(2 * TH) - np.abs(h)[..., None] - np.abs(k)[..., None])
    return np.trapezoid(e * np.cos(N * TH), TH, axis=-1) / np.trapezoid(e, TH, axis=-1)


def coulomb_map(N, bb, gg):
    dg._init(f"Z{N}", 0)
    R = dg.S.g.solve(bb, gg)
    r = harmonic_ratio(R["h"], R["k"], N)
    ordered = R["t"] > 0.3          # class-ansatz ordered branch (disordered: t = 0)
    return R, r, ordered & (r < 1 / (2 * D))


def beta_c2(N, gammas, bmax=12.0, nb=1200):
    """Upper edge of the Coulomb window along each gamma (first ordered beta with r >= 1/2d)."""
    bb = np.linspace(0.05, bmax, nb)
    R, r, C = coulomb_map(N, bb, np.asarray(gammas, float))
    out = []
    for j in range(len(gammas)):
        o = np.flatnonzero(R["t"][:, j] > 0.3)
        if not len(o):
            out.append((None, None)); continue
        up = [i for i in o if r[i, j] >= 1 / (2 * D)]
        b1 = float(bb[o[0]])
        out.append((b1, float(bb[up[0]]) if up and up[0] > o[0] else (b1 if up else None)))
    return out


def draw_coulomb(ax, N, Dg, nb=240, ng=200):
    """Hatch the MF Coulomb region on an axis that already shows Diagram Dg (only where Dg is ordered)."""
    bb = np.linspace(Dg.bs[0], Dg.bs[-1], nb); gg = np.linspace(min(Dg.gs), max(Dg.gs), ng)
    R, r, C = coulomb_map(N, bb, gg)
    ii = np.abs(Dg.bs[:, None] - bb[None, :]).argmin(0); jj = np.abs(Dg.gs[:, None] - gg[None, :]).argmin(0)
    O = Dg.N[np.ix_(ii, jj)] == "ordered"
    # only the ordered region connected to the top-right corner (the phase that contains gamma = 0, large beta);
    # the lower ordered bands of Z7..Z12 at gamma < -1 are MC ice, where the criterion does not apply
    from scipy import ndimage
    lab, _ = ndimage.label(O)
    Cm = C & (lab == lab[-1, -1]) if lab[-1, -1] else C & O
    # drop small-beta specks (t just above threshold, h ~ 0): keep components reaching beta > 0.8
    lab, n = ndimage.label(Cm)
    for c in range(1, n + 1):
        if bb[np.flatnonzero((lab == c).any(1))].max() < 0.8:
            Cm[lab == c] = False
    if Cm.any():
        ax.contourf(bb, gg, Cm.T.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=3)
        ax.contour(bb, gg, Cm.T.astype(float), levels=[0.5], colors="#1a9850", linewidths=1.2, zorder=4)
    return Cm


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import postprocess as pp
    Ns = list(range(4, 13))
    fig, axs = plt.subplots(3, 3, figsize=(10.5, 8.4)); axs = axs.ravel()
    table = {}
    for ax, N in zip(axs, Ns):
        Dg = pp.Diagram(f"Z{N}_adj0")
        Dg.draw(ax, ms=3)
        draw_coulomb(ax, N, Dg)
        ax.set_title(f"$\\mathbb{{Z}}_{{{N}}}$", fontsize=9)
        ax.tick_params(labelsize=6.5); ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
        gs_tab = [1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0]
        table[f"Z{N}"] = {str(g): w for g, w in zip(gs_tab, beta_c2(N, gs_tab))}
        print(N, table[f"Z{N}"], flush=True)
    fig.tight_layout()
    out = HERE / "figures" / "panels"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "zn_coulomb.png", dpi=200); fig.savefig(out / "zn_coulomb.pdf"); plt.close(fig)
    json.dump(dict(criterion="c_N/c_0 < 1/(2d), Alessandrini NPB215 (1983) 337; (beta_c1, beta_c2) per gamma",
                   windows=table), open(HERE / "results" / "coulomb.json", "w"), indent=1)


if __name__ == "__main__":
    main()
