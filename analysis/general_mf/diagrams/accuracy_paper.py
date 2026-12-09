"""Paper version of the accuracy comparison (accuracy.py): one row of three panels,
BI vs SU(2), Sigma(360x3) vs SU(3), Z12 vs U(1), with only the verified Monte Carlo landmarks.

    python accuracy_paper.py      # figures/accuracy/accuracy_paper.{png,pdf}
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import accuracy as A
import mft_fast as mf
import postprocess as pp

MC = dict(color="#d95f02", mec="k", mew=0.6, zorder=8, ls="")


def panel_su2(ax):
    D = pp.Diagram("BI_adj0"); D.draw(ax, ms=3)
    g, c = mf.Group("BI"), A.Quad("SU2")
    tpc = A.triple_DCO(c, 0.2, 1.5, 0.0, 8.0)
    A.plot_cont(ax, A.lines(c, 0.0, 4.0, -2.0, 4.0, tpc))
    A.draw_freeze(ax, g, (5.74, 5.90), "", 0, 4, -2, 4)
    ax.plot(0, 2.5, "s", ms=6, clip_on=False, **MC)              # SO(3) transition, Bhanot-Creutz
    ax.plot(1.5, 0.9, "*", ms=10, **MC)                          # endpoint, Bhanot-Creutz
    ax.annotate("", (A.Z2C, 4.0), (A.Z2C, 3.4), arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.2), zorder=9)
    ax.set_xlim(0, 4); ax.set_ylim(-2, 4)
    ax.set_title(r"$\mathbb{BI}$ vs SU(2)", fontsize=9)


def panel_su3(ax):
    D = pp.Diagram("S1080_adj0"); D.draw(ax, ms=3)
    g, c = mf.Group("S1080"), A.Quad("SU3")
    k = 8 / 9
    tpc = A.triple_DCO(c, 0.2, 3.0, 0.0, 25.0, it=12)
    A.plot_cont(ax, A.lines(c, 0.0, 16.0, -4.0, 6.0, tpc, n=12))
    A.draw_freeze(ax, g, (3.58, 3.94), "", 0, 10, -4, 6)
    line = np.array([(3.27, 3.0), (3.47, 2.75), (3.66, 2.5), (3.77, 2.35), (3.85, 2.25)])   # Blum et al. Table 1
    ax.plot(np.r_[line[:, 0], 4.00], k * np.r_[line[:, 1], 2.06], "-", color="#d95f02", lw=1.5, zorder=7)
    ax.plot(line[:, 0], k * line[:, 1], "o", ms=4, **MC)
    ax.plot(4.00, k * 2.06, "*", ms=10, **MC)
    ax.plot(0, k * 6.5, "s", ms=6, clip_on=False, **MC)
    ax.annotate("", (0.67, 6.0), (0.67, 5.2), arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.2), zorder=9)
    ax.set_xlim(0, 10); ax.set_ylim(-4, 6)
    ax.set_title(r"$\Sigma(360\times3)$ vs SU(3)", fontsize=9)


def panel_u1(ax):
    D = pp.Diagram("Z12_adj0"); D.draw(ax, ms=3)
    g, c = mf.Group("Z12"), mf.Group("Z720")
    c.seed_n = (61, 61)
    tpc = A.triple_DCO(c, 0.2, 1.0, 0.0, 2.0)
    A.plot_cont(ax, A.lines(c, 0.1, 4.0, -3.0, 2.0, tpc))
    A.draw_freeze(ax, g, (6.0,), "", 0.1, 4, -3, 2)
    ax.plot([1.0190, 1.1709, 1.4381], [0, -0.2, -0.5], "-", color="#d95f02", lw=1.5, zorder=7)
    ax.plot([1.0190, 1.1709, 1.4381], [0, -0.2, -0.5], "o", ms=4, **MC)
    ax.annotate("", (A.Z2C, 2.0), (A.Z2C, 1.6), arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.2), zorder=9)
    ax.set_xlim(0, 4); ax.set_ylim(-3, 2)
    ax.set_title(r"$\mathbb{Z}_{12}$ vs U(1)", fontsize=9)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for ax, f in zip(axs, (panel_su2, panel_su3, panel_u1)):
        f(ax)
        ax.tick_params(labelsize=7); ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
        leg = ax.get_legend()
        if leg:
            leg.remove()
    hand = [Line2D([], [], color="#1b9e77", ls="--", lw=1.4, label="MF, continuous group"),
            Line2D([], [], color="#7b3294", ls="-.", lw=0.9, label="freezing (estimate)"),
            Line2D([], [], marker="o", color="#d95f02", mec="k", lw=1.5, ms=4, label="MC first-order line"),
            Line2D([], [], marker="*", color="#d95f02", mec="k", ls="", ms=9, label="MC endpoint"),
            Line2D([], [], marker="s", color="#d95f02", mec="k", ls="", ms=6, label=r"MC, $\beta=0$"),
            Line2D([], [], marker=r"$\uparrow$", color="#d95f02", ls="", ms=8, label=r"MC centre limit, $\gamma\to\infty$")]
    fig.legend(handles=hand, loc="lower center", ncol=6, fontsize=6.3, frameon=False, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(A.OUT / "accuracy_paper.png", dpi=200); fig.savefig(A.OUT / "accuracy_paper.pdf"); plt.close(fig)


if __name__ == "__main__":
    main()
