"""Accuracy of the mean-field (MF) phase diagrams: Monte Carlo (MC) landmarks of the continuous
groups overlaid on the traced diagrams of the discrete subgroups that approximate them.

    python accuracy.py          # writes figures/accuracy/{SU2_BI,SU3_S1080,U1_Z12}.{png,pdf}
                                #        and figures/accuracy/accuracy.md

Comparisons: BI vs SU(2), Sigma(360x3) = S1080 vs SU(3), Z12 vs U(1).

Normalisation. Our plaquette weight is exp[beta Re chi_F/n_F + gamma chi_A/n_A] (core/mft_fast.py),
with chi_A = |chi_F|^2 - 1 for BI and S1080 (checked element by element on the matrices).
  * SU(2), Bhanot-Creutz:  beta_F (1/2)Tr U + beta_A (1/3)Tr_adj U  ->  beta = beta_F, gamma = beta_A.
  * SU(3), Blum et al.:    beta_f (1/3)Re Tr U + beta_a (1/9)|Tr U|^2
                           = ... + (8/9) beta_a chi_A/8 + const       ->  beta = beta_f, gamma = (8/9) beta_a.
  * U(1):                  beta cos th + gamma cos 2th, identical to our Z_N action.

Besides the traced (general, non-class) diagrams, the class ansatz of mft_fast is solved for
  * the discrete group itself (exact positions of the class-phase lines and triple points), and
  * the continuous group, by quadrature over its classes with the Haar weight (SU(2): 1-d in the
    half-angle; SU(3): 2-d in the eigenphases; U(1): Z_720), which separates the error of the mean
    field itself from the error of the discrete approximation.
The general diagrams are used to check that the class phases are the global minima where we quote them.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "core"))
import mft_fast as mf  # noqa: E402

OUT = HERE / "figures" / "accuracy"
EPS = 1e-5
Z2C = 0.5 * np.log(1 + np.sqrt(2))   # 0.4407, exact (self-duality)


# ---------------------------------------------------------------- continuous groups by quadrature
class Quad(mf.Group):
    """Class-ansatz free energy of a continuous group: the class sum becomes a Haar quadrature."""
    def __init__(self, kind, M=None, d=4):
        self.name, self.d, self.adj_idx, self.adjoint_label = kind, d, 0, "adjoint"
        if kind == "SU2":
            M = M or 800
            psi = (np.arange(M) + 0.5) * np.pi / M                 # U = diag(e^{i psi}, e^{-i psi})
            w = np.sin(psi) ** 2
            fF, fA = np.cos(psi), (1 + 2 * np.cos(2 * psi)) / 3
            self.h_symmetric = True                                 # centre -1: psi -> pi - psi
        elif kind == "SU3":
            M = M or 90            # converged: beta_c1 and the gamma lines agree with M = 120 to 1e-12
            p = 2 * np.pi * np.arange(M) / M
            a, b = np.meshgrid(p, p, indexing="ij")
            z = np.stack([np.exp(1j * a), np.exp(1j * b), np.exp(-1j * (a + b))])
            w = (np.abs(z[0] - z[1]) * np.abs(z[0] - z[2]) * np.abs(z[1] - z[2])) ** 2
            tr = z.sum(0)
            fF, fA = tr.real / 3, (np.abs(tr) ** 2 - 1) / 8
            keep = w > 1e-12 * w.max()
            w, fF, fA = w[keep], fF[keep], fA[keep]
            self.h_symmetric = False
        else:
            raise ValueError(kind)
        w = w / w.sum()
        self.nF = self.nA = 1.0
        self.fF, self.fA, self.lw = fF.ravel(), fA.ravel(), np.log(w.ravel())
        self.t_max, self.u_max = np.abs(self.fF).max(), np.abs(self.fA).max()
        self.k_symmetric_at_h0 = False
        self.seed_n = (61, 61) if kind == "SU2" else (41, 41)
        self.scan_n = 401 if kind == "SU2" else 161


# ---------------------------------------------------------------- transitions of the class ansatz
def kind(h, k):
    if abs(h) < EPS and abs(k) < EPS:
        return "D"          # disordered (confined)
    if abs(h) < EPS:
        return "C"          # links on the centre (Z2 for SU(2), Z3 for SU(3), {0, pi} for U(1))
    return "O"              # ordered


def branch(g, h, k, b, ga):
    h1, k1, F, ok = g.newton(np.array([h]), np.array([k]), b, ga)
    return h1[0], k1[0], (F[0] if ok[0] else np.inf)


def first_transition(g, axis, fixed, lo, hi, n=None, it=45):
    """Scan the global class-ansatz minimum along beta (axis='b', gamma fixed) or gamma (axis='g',
    beta fixed) and bisect the first jump. Returns (x*, kind_left, kind_right, state_left, state_right)
    or None."""
    n = n or getattr(g, "scan_n", 401)
    xs = np.linspace(lo, hi, n)
    sn = getattr(g, "seed_n", (301, 301))       # the quadrature groups need a small seed table (memory)
    R = g.solve(xs, [fixed], seed_n=sn) if axis == "b" else g.solve([fixed], xs, seed_n=sn)
    H, K = R["h"].ravel(), R["k"].ravel()
    for i in range(1, n):
        if abs(H[i] - H[i - 1]) + abs(K[i] - K[i - 1]) > 1e-4 * (1 + abs(H[i]) + abs(K[i])):
            xl, xr, sl, sr = xs[i - 1], xs[i], (H[i - 1], K[i - 1]), (H[i], K[i])
            bg = (lambda x: (x, fixed)) if axis == "b" else (lambda x: (fixed, x))
            for _ in range(it):
                xm = 0.5 * (xl + xr)
                a = branch(g, *sl, *bg(xm)); c = branch(g, *sr, *bg(xm))
                if a[2] <= c[2]:
                    xl, sl = xm, a[:2]
                else:
                    xr, sr = xm, c[:2]
            return 0.5 * (xl + xr), kind(*sl), kind(*sr), sl, sr
    return None


def plaq(g, h, k):
    _, t, u = g.moments(np.array([h]), np.array([k]))
    return float(t[0] ** 4)


def triple_DCO(g, blo, bhi, glo, ghi, it=20):
    """Triple point disordered / centre / ordered: largest beta at which the first transition upward
    in gamma from the disordered phase goes into the centre phase."""
    def up(b):
        r = first_transition(g, "g", b, glo, ghi)
        return r
    for _ in range(it):
        bm = 0.5 * (blo + bhi)
        r = up(bm)
        if r is not None and r[2] == "C":
            blo = bm
        else:
            bhi = bm
    r = up(blo)
    return 0.5 * (blo + bhi), r[0]


def lines(g, b0, b1, g0, g1, tp, n=40):
    """Class-ansatz phase lines for plotting: D-C (along gamma, beta < beta_tp), D-O and C-O (along beta)."""
    out = {"DC": [], "DO": [], "CO": []}
    # the centre state has t = 0, so its free energy does not depend on beta: the D-C line is flat
    out["DC"] = [(0.0, tp[1]), (tp[0], tp[1])]
    for ga in np.linspace(g0, g1, n):
        r = first_transition(g, "b", ga, b0, b1)
        if r:
            out["DO" if "D" in (r[1], r[2]) else "CO"].append((r[0], ga))
    return {k: np.array(v).reshape(-1, 2) for k, v in out.items()}


# ---------------------------------------------------------------- general (traced) diagram
def general_D_edge(D, ga):
    """beta of the first non-disordered fine-grid point on the row gamma = ga of the traced diagram,
    and the name of the phase entered."""
    bf, gf, NF = D.fine_names()
    j = np.abs(gf - ga).argmin()
    col = NF[:, j]
    i = np.flatnonzero(col != "disordered")[0]
    return 0.5 * (bf[i - 1] + bf[i]), col[i], bf[1] - bf[0], gf[j]


def freeze_gap(gr, b, ga):
    """Smallest action gap beta(1 - fF) + gamma(1 - fA) between the identity and a non-central class
    (central elements have fA = 1; their gap is the separate Z_n freezing, not the one quoted)."""
    m = (gr.fF < 1 - 1e-9) & (gr.fA < 1 - 1e-9)
    return np.min(np.multiply.outer(b, 1 - gr.fF[m]) + np.multiply.outer(ga, 1 - gr.fA[m]), axis=-1)


def frozen_ratio(gr, b, ga, beta_f):
    """Smallest action gap at (b, ga) over the gap at the Wilson-axis freezing coupling beta_f
    (> 1: beyond the equal-gap freezing estimate)."""
    m = (gr.fF < 1 - 1e-9) & (gr.fA < 1 - 1e-9)
    i = np.argmax(np.where(m, gr.fF, -9))
    return float(freeze_gap(gr, b, ga) / (beta_f * (1 - gr.fF[i])))


def draw_freeze(ax, gr, bf_range, lab, b0, b1, g0, g1):
    """Heuristic freezing line: equal smallest action gap as at the Wilson-axis freezing coupling."""
    m = (gr.fF < 1 - 1e-9) & (gr.fA < 1 - 1e-9)
    i = np.argmax(np.where(m, gr.fF, -9))
    gaps = [bf * (1 - gr.fF[i]) for bf in bf_range]
    B, G = np.meshgrid(np.linspace(b0, b1, 300), np.linspace(g0, g1, 300), indexing="ij")
    Z = freeze_gap(gr, B, G)
    if len(gaps) == 2:
        ax.contourf(B, G, Z, levels=[min(gaps), max(gaps)], colors=["#7b3294"], alpha=0.18, zorder=3)
    ax.contour(B, G, Z, levels=sorted(gaps), colors="#7b3294", linewidths=0.9, linestyles="-.", zorder=3)
    return Line2D([], [], color="#7b3294", ls="-.", label=lab)


def plot_cont(ax, L, col="#1b9e77"):
    for k in L:
        P = L[k]
        if len(P) > 1:
            P = P[np.argsort(P[:, 0] if k == "DC" else P[:, 1])]
            ax.plot(P[:, 0], P[:, 1], "--", color=col, lw=1.4, zorder=4)
    return Line2D([], [], color=col, ls="--", lw=1.4, label="MF of the continuous group (class ansatz)")


def rel(mf_, mc):
    return f"{100 * (mf_ - mc) / abs(mc):+.0f}%"


# ================================================================ SU(2) vs BI
def su2(rows):
    import postprocess as pp
    D = pp.Diagram("BI_adj0")
    g, c = mf.Group("BI"), Quad("SU2")
    tp = triple_DCO(g, 0.2, 1.2, 0.0, 5.0)
    tpc = triple_DCO(c, 0.2, 1.5, 0.0, 8.0)
    so3 = first_transition(g, "g", 0.0, 0.0, 5.0)[0]
    so3c = first_transition(c, "g", 0.0, 0.0, 8.0)[0]
    z2 = first_transition(mf.Group("Z2"), "b", 0.0, 0.05, 1.5)[0]
    co_top = {ga: first_transition(g, "b", ga, 0.05, 1.5)[0] for ga in (4.0, 10.0, 40.0)}
    bc0 = first_transition(g, "b", 0.0, 0.05, 5.0)
    bc0c = first_transition(c, "b", 0.0, 0.05, 5.0)
    gen0 = general_D_edge(D, 0.0)
    ep = {}
    for ga in (0.9, 1.04, 0.78):
        r = first_transition(g, "b", ga, 0.05, 5.0); rc = first_transition(c, "b", ga, 0.05, 5.0)
        ep[ga] = (r[0], rc[0], plaq(g, *r[4]) - plaq(g, *r[3]), general_D_edge(D, ga))
    # the D-O jump along the line: does it ever vanish in the window?
    jumps = []
    for ga in np.linspace(-1.0, tp[1] - 0.05, 12):
        r = first_transition(g, "b", ga, 0.05, 6.0)
        jumps.append((ga, r[0], plaq(g, *r[4]) - plaq(g, *r[3])))
    print("SU2: TP", tp, "cont", tpc, "SO3", so3, so3c, "Z2", z2, co_top, "bc0", bc0[0], bc0c[0], "gen", gen0)
    print("SU2 jumps", jumps)

    rows += [
        ("**SU(2) vs BI** ($\\beta=\\beta_F$, $\\gamma=\\beta_A$)", "", "", "", ""),
        ("SO(3) transition on $\\beta=0$ axis, $\\gamma$", "~2.5", f"{so3:.3f} (SU(2) MF: {so3c:.3f})", rel(so3, 2.5),
         "MC: Bhanot-Creutz, as quoted in hep-lat/9403001 ('~2.5'); verified as quoted. BI and SU(2) MF D-C line."),
        ("Triple point $(\\beta,\\gamma)$", "(0.55, 2.34)", f"({tp[0]:.3f}, {tp[1]:.3f}) (SU(2) MF: ({tpc[0]:.3f}, {tpc[1]:.3f}))",
         f"beta {rel(tp[0], 0.55)}, gamma {rel(tp[1], 2.34)}",
         "MC value unverified (Bhanot-Creutz figure; not found in accessible text). Our diagram: exact TP (0.4611, 2.7251)."),
        ("Large-$\\gamma$ limit: $\\mathbb{Z}_2$ transition $\\beta_c$", f"{Z2C:.4f}", f"{z2:.4f} (Z2 MF); BI C-O line at gamma=4,10,40: "
         + ", ".join(f"{v:.4f}" for v in co_top.values()), rel(z2, Z2C), "MC exact (self-duality); verified (hep-lat/9403001, hep-lat/0404015)."),
        ("Endpoint of first-order line", "(1.5, 0.9) BC; (1.38(3), 1.04(1)) Grady",
         f"no endpoint; D-O line at gamma=0.9: beta={ep[0.9][0]:.3f}, at gamma=1.04: beta={ep[1.04][0]:.3f} (SU(2) MF: {ep[0.9][1]:.3f}, {ep[1.04][1]:.3f})",
         f"beta {rel(ep[0.9][0], 1.5)} (BC), {rel(ep[1.04][0], 1.38)} (Grady)",
         f"MF line stays first order through the MC endpoint and across gamma=0 (plaquette jump {ep[0.9][2]:.2f} at gamma=0.9). "
         "BC (1.5,0.9) verified as quoted in hep-lat/9403001; Grady hep-lat/0404015 verified; (1.57,0.78) unverified."),
        ("Wilson axis ($\\gamma=0$)", "no transition (crossover)", f"first order at beta={bc0[0]:.4f} (SU(2) MF: {bc0c[0]:.4f}); traced diagram {gen0[0]:.3f}+-{gen0[2] / 2:.3f}",
         "qualitative", "MF artefact: spurious first-order transition."),
        ("Freezing check (heuristic): action gap at MC landmark / gap at BI $\\beta_f$=5.82", "-",
         f"TP (0.55,2.34): {frozen_ratio(g, 0.55, 2.34, 5.82):.2f}; endpoint (1.5,0.9): {frozen_ratio(g, 1.5, 0.9, 5.82):.2f}", "-",
         "Ratio > 1: the MC landmark lies where BI would already be frozen (equal smallest action gap as on the Wilson axis). "
         "Only the endpoint region is safely below BI freezing."),
        ("Mean-plaquette MF (literature), TP / endpoint", "(0.46, 2.39) / (1.87, 0.27)", "-", "-",
         "Literature MF values, unverified; not our method (theirs has an endpoint, ours does not)."),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    hand = D.draw(ax, ms=4)
    L = lines(c, 0.0, 4.0, -2.0, 4.0, tpc)
    hand.append(plot_cont(ax, L))
    hand.append(draw_freeze(ax, g, (5.74, 5.90), r"BI freezing, equal-gap estimate from $\beta_f=5.82(8)$ (heuristic)", 0, 4, -2, 4))
    mc = dict(color="#d95f02", mec="k", mew=0.6, zorder=8)
    ax.plot([0, 0.55], [2.5, 2.34], "-", color="#d95f02", lw=2, zorder=7)
    ax.plot([0.55, 1.5], [2.34, 0.9], "-", color="#d95f02", lw=2, zorder=7)
    ax.plot([0.55, Z2C], [2.34, 4.0], "-", color="#d95f02", lw=2, zorder=7)
    ax.plot(0, 2.5, "s", ms=8, clip_on=False, **mc)
    ax.plot(0.55, 2.34, "D", ms=8, mfc="white", **{k: v for k, v in mc.items() if k != "color"}, color="#d95f02")
    ax.plot(1.5, 0.9, "*", ms=14, **mc)
    ax.errorbar(1.38, 1.04, xerr=0.03, yerr=0.01, fmt="P", ms=9, color="#d95f02", mec="k", zorder=8)
    ax.annotate(r"$\mathbb{Z}_2$: $\beta_c\to0.4407$ as $\gamma\to\infty$", (Z2C, 4.0), (1.0, 3.55), fontsize=7,
                arrowprops=dict(arrowstyle="->", color="#d95f02"), color="#d95f02", zorder=9)
    hand += [Line2D([], [], color="#d95f02", lw=2, label="MC first-order lines (Bhanot-Creutz; sketch through landmarks)"),
             Line2D([], [], marker="s", ls="", **mc, ms=7, label=r"MC SO(3) transition, $\beta=0$, $\gamma\approx2.5$"),
             Line2D([], [], marker="D", ls="", color="#d95f02", mfc="white", mec="k", ms=7, label="MC triple point (0.55, 2.34) (unverified)"),
             Line2D([], [], marker="*", ls="", **mc, ms=11, label="MC endpoint (1.5, 0.9), Bhanot-Creutz"),
             Line2D([], [], marker="P", ls="", color="#d95f02", mec="k", ms=8, label="MC endpoint (1.38, 1.04), Grady 2004")]
    hand = [h for h in hand if h.get_label() not in ("continuous",)]
    ax.set_xlim(0, 4); ax.set_ylim(-2, 4)
    ax.legend(handles=hand, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.92)
    ax.set_title(r"$\mathbb{BI}$ mean field vs SU(2) Monte Carlo ($\beta=\beta_F$, $\gamma=\beta_A$)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "SU2_BI.png", dpi=170); fig.savefig(OUT / "SU2_BI.pdf"); plt.close(fig)


# ================================================================ SU(3) vs S1080
def su3(rows):
    import postprocess as pp
    D = pp.Diagram("S1080_adj0")
    g, c = mf.Group("S1080"), Quad("SU3")
    k = 8 / 9
    line = [(3.27, 3.0), (3.47, 2.75), (3.66, 2.5), (3.77, 2.35), (3.85, 2.25)]   # (beta_f, beta_a), Blum Table 1
    tp = triple_DCO(g, 0.2, 1.5, 0.0, 7.0)
    tpc = triple_DCO(c, 0.2, 3.0, 0.0, 25.0, it=12)
    ax0 = first_transition(g, "g", 0.0, 0.0, 8.0)[0]
    ax0c = first_transition(c, "g", 0.0, 0.0, 25.0)[0]
    z3 = first_transition(mf.Group("Z3"), "b", 0.0, 0.05, 2.0)[0]
    bc0 = first_transition(g, "b", 0.0, 0.05, 8.0)[0]
    bc0c = first_transition(c, "b", 0.0, 0.05, 16.0)[0]
    print("SU3: TP", tp, tpc, "adj axis", ax0, ax0c, "Z3", z3, "bc0", bc0, bc0c)
    rows.append(("**SU(3) vs $\\Sigma(360\\times3)$** ($\\beta=\\beta_f$, $\\gamma=\\frac89\\beta_a$)", "", "", "", ""))
    devs = []
    for bf_, ba in line:
        ga = k * ba
        r = first_transition(g, "b", ga, 0.05, 8.0); rc = first_transition(c, "b", ga, 0.05, 16.0)
        gen = general_D_edge(D, ga)
        devs.append((r[0] - bf_) / bf_)
        rows.append((f"Bulk line at $\\gamma={ga:.3f}$ ($\\beta_a={ba}$), $\\beta$", f"{bf_}",
                     f"{r[0]:.3f} (SU(3) MF: {rc[0]:.3f}; traced {gen[0]:.2f})", rel(r[0], bf_),
                     f"Blum et al. Table 1, verified. Plaquette jump MF {plaq(g, *r[4]) - plaq(g, *r[3]):.2f}."))
    rep = first_transition(g, "b", k * 2.06, 0.05, 8.0); repc = first_transition(c, "b", k * 2.06, 0.05, 16.0)
    rows += [
        ("Endpoint $(\\beta,\\gamma)$", "(4.00(7), 1.83(7)) [$\\beta_a$=2.06(8)]",
         f"no endpoint; D-O line at gamma=1.83: beta={rep[0]:.3f} (SU(3) MF: {repc[0]:.3f})", f"beta {rel(rep[0], 4.00)}",
         "Blum et al. eq. (8), verified. MF line continues first order to gamma<0 (triple point with a non-class phase near (11.4,-9.1))."),
        ("Pure-adjoint axis ($\\beta=0$), $\\gamma$", "5.78(27) [$\\beta_a$=6.5(3)]", f"{ax0:.3f} (SU(3) MF: {ax0c:.3f})", rel(ax0, k * 6.5),
         "Blum et al. introduction, verified (not 5.8 in beta_a: 5.8 is the gamma value)."),
        ("Large-$\\gamma$ limit: $\\mathbb{Z}_3$ $\\beta_c$", "0.67", f"{z3:.4f} (Z3 MF)", rel(z3, 0.67), "Blum et al. introduction, verified."),
        ("Triple point (D / Z3 centre / ordered)", "not quoted", f"({tp[0]:.3f}, {tp[1]:.3f}) (SU(3) MF: ({tpc[0]:.3f}, {tpc[1]:.3f}))", "-",
         "No MC value found in Blum et al. or Bhanot 1981 abstract."),
        ("Freezing check (heuristic): action gap / gap at $\\beta_f$=3.58-3.94", "-",
         f"MC line (3.27,2.67): {frozen_ratio(g, 3.27, k * 3.0, 3.94):.1f}-{frozen_ratio(g, 3.27, k * 3.0, 3.58):.1f}; "
         f"endpoint (4.00,1.83): {frozen_ratio(g, 4.0, k * 2.06, 3.94):.1f}-{frozen_ratio(g, 4.0, k * 2.06, 3.58):.1f}", "-",
         "Every SU(3) MC landmark lies deep in the region where S1080 is frozen by this estimate, so S1080 vs SU(3) there "
         "compares a frozen discrete theory with SU(3); compare also the SU(3) MF column."),
        ("Wilson axis ($\\gamma=0$)", "no transition (crossover)", f"first order at beta={bc0:.4f} (SU(3) MF: {bc0c:.4f})", "qualitative",
         "MF artefact. S1080 Wilson freezing beta_f ~3.6-3.9 (MC) lies below this."),
    ]
    print("SU3 line devs", devs)

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    hand = D.draw(ax, ms=4)
    L = lines(c, 0.0, 16.0, -4.0, 6.0, tpc, n=12)
    hand.append(plot_cont(ax, L))
    hand.append(draw_freeze(ax, g, (3.58, 3.94), r"$\Sigma(360\times3)$ freezing, equal-gap estimate from $\beta_f$=3.58-3.94 (heuristic)", 0, 10, -4, 6))
    col = "#d95f02"
    P = np.array([(b, k * a) for b, a in line])
    ax.plot(np.r_[P[:, 0], 4.00], np.r_[P[:, 1], k * 2.06], "-", color=col, lw=2, zorder=7)
    ax.plot(P[:, 0], P[:, 1], "o", color=col, mec="k", ms=6, zorder=8)
    ax.errorbar(4.00, k * 2.06, xerr=0.07, yerr=k * 0.08, fmt="*", ms=14, color=col, mec="k", zorder=8)
    ax.errorbar(0, k * 6.5, yerr=k * 0.3, fmt="s", ms=8, color=col, mec="k", zorder=8, clip_on=False)
    ax.annotate(r"$\mathbb{Z}_3$: $\beta_c\to0.67$ as $\gamma\to\infty$", (0.67, 6.0), (1.6, 5.4), fontsize=7,
                arrowprops=dict(arrowstyle="->", color=col), color=col, zorder=9)
    hand += [Line2D([], [], marker="o", color=col, mec="k", lw=2, label="MC bulk first-order line (Blum et al. 1995, Table 1)"),
             Line2D([], [], marker="*", ls="", color=col, mec="k", ms=11, label="MC endpoint (4.00(7), 1.83(7))"),
             Line2D([], [], marker="s", ls="", color=col, mec="k", ms=7, label=r"MC pure adjoint, $\gamma=\frac{8}{9}\cdot6.5(3)$")]
    hand = [h for h in hand if h.get_label() not in ("continuous",)]
    ax.set_xlim(0, 10); ax.set_ylim(-4, 6)
    ax.legend(handles=hand, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.92)
    ax.set_title(r"$\Sigma(360\times3)$ mean field vs SU(3) Monte Carlo ($\beta=\beta_f$, $\gamma=\frac{8}{9}\beta_a$)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "SU3_S1080.png", dpi=170); fig.savefig(OUT / "SU3_S1080.pdf"); plt.close(fig)


# ================================================================ U(1) vs Z12
def u1(rows):
    import postprocess as pp
    D = pp.Diagram("Z12_adj0")
    g, c = mf.Group("Z12"), mf.Group("Z720")
    c.seed_n = (61, 61)
    mc = [(0.0, 1.0111331, "torus", "Arnold et al. hep-lat/0210010 (1.0111331(21))"),
          (0.0, 1.0190, "sphere", "Jersak-Lang-Neuhaus hep-lat/9606013 Table 8 (1.0190(1), spherical lattice)"),
          (-0.2, 1.1709, "sphere", "JLN Table 8 (1.1709(2))"), (-0.5, 1.4381, "sphere", "JLN Table 8 (1.4381(1))")]
    rows.append(("**U(1) vs $\\mathbb{Z}_{12}$** (identical action $\\beta\\cos\\theta+\\gamma\\cos2\\theta$)", "", "", "", ""))
    for ga, bmc, top, src in mc:
        r = first_transition(g, "b", ga, 0.05, 4.0); rc = first_transition(c, "b", ga, 0.05, 4.0)
        gen = general_D_edge(D, ga)
        rows.append((f"Confined-Coulomb $\\beta_c$ at $\\gamma={ga}$ ({top})", f"{bmc}",
                     f"{gen[0]:.3f}+-{gen[2] / 2:.3f} traced (-> {gen[1].split(' (')[0]}); class {r[0]:.4f}; U(1) MF {rc[0]:.4f}",
                     rel(gen[0], bmc), f"{src}; verified."))
    tp = triple_DCO(g, 0.2, 1.0, 0.0, 2.0); tpc = triple_DCO(c, 0.2, 1.0, 0.0, 2.0)
    z2 = first_transition(mf.Group("Z2"), "b", 0.0, 0.05, 1.5)[0]
    co_top = first_transition(g, "b", 2.0, 0.05, 1.5)[0]
    print("U1: TP", tp, tpc, "Z2", z2, co_top)
    rows += [
        ("Tricritical point", "$\\gamma_{TCP}=-0.11(5)$, $\\beta\\approx1.09$",
         "none (MF transition first order everywhere); nearest feature: triple point D/ordered/non-class at (1.256, -0.155)", "-",
         "gamma_TCP from Evertz et al. as quoted in JLN hep-lat/9606013, verified as quoted; beta~1.09 unverified (interpolates the MC line). "
         "Later MC (hep-lat/0210010) finds gamma=0 weakly first order."),
        ("Large-$\\gamma$ limit ($\\mathbb{Z}_2$), $\\beta_c$", f"{Z2C:.4f}", f"{z2:.4f} (Z2 MF); Z12 C-O line at gamma=2: {co_top:.4f}", rel(z2, Z2C),
         "Exact; links -> {0, pi} as gamma -> infinity."),
        ("Triple point D / Z2 / ordered", "not quoted", f"({tp[0]:.4f}, {tp[1]:.4f}) (U(1) MF ({tpc[0]:.4f}, {tpc[1]:.4f}))", "-", "No MC value found."),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    hand = D.draw(ax, ms=4)
    L = lines(c, 0.1, 4.0, -3.0, 2.0, tpc)
    hand.append(plot_cont(ax, L))
    hand.append(draw_freeze(ax, g, (6.0,), r"$\mathbb{Z}_{12}$ freezing, equal-gap estimate from $\beta_{c2}\approx6$ (heuristic)", 0.1, 4, -3, 2))
    col = "#d95f02"
    ax.plot([1.0190, 1.1709, 1.4381], [0, -0.2, -0.5], "o-", color=col, mec="k", ms=7, lw=2, zorder=8)
    ax.plot(1.0111331, 0, "^", color=col, mec="k", ms=8, zorder=8)
    ax.errorbar(1.09, -0.11, yerr=0.05, fmt="D", color=col, mfc="white", mec="k", ms=7, zorder=8)
    ax.annotate(r"$\mathbb{Z}_2$: $\beta_c\to0.4407$ as $\gamma\to\infty$", (Z2C, 2.0), (0.9, 1.75), fontsize=7,
                arrowprops=dict(arrowstyle="->", color=col), color=col, zorder=9)
    hand += [Line2D([], [], marker="o", color=col, mec="k", lw=2, label=r"MC $\beta_c(\gamma)$, spherical lattice (Jersák-Lang-Neuhaus 1996)"),
             Line2D([], [], marker="^", ls="", color=col, mec="k", ms=7, label=r"MC $\beta_c=1.0111$, torus (Arnold et al. 2003)"),
             Line2D([], [], marker="D", ls="", color=col, mfc="white", mec="k", ms=7, label=r"MC tricritical $\gamma=-0.11(5)$ (Evertz et al.; $\beta$ interpolated)")]
    hand = [h for h in hand if h.get_label() not in ("continuous",)]
    ax.legend(handles=hand, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.92)
    ax.set_title(r"$\mathbb{Z}_{12}$ mean field vs U(1) Monte Carlo ($\beta\cos\theta+\gamma\cos2\theta$)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "U1_Z12.png", dpi=170); fig.savefig(OUT / "U1_Z12.pdf"); plt.close(fig)


PREAMBLE = """# Mean field vs Monte Carlo: landmarks

Generated by `diagrams/accuracy.py`; figures `SU2_BI`, `SU3_S1080`, `U1_Z12` (.png/.pdf) in this folder.

**Normalisation.** Our plaquette weight is exp[beta Re chi_F/n_F + gamma chi_A/n_A] with n_F, n_A the
irrep dimensions (core/mft_fast.py). chi_A = |chi_F|^2 - 1 was checked on every element of BI and S1080.
- SU(2): Bhanot-Creutz S = sum beta(1 - Tr U/2) + beta_A(1 - Tr_A U/3) (written out in hep-lat/9403001 eq. 2):
  beta = beta_F, gamma = beta_A. Checked also by the limits: the BI centre-to-ordered line tends to the Z2 MF
  beta_c (0.4592) as gamma -> infinity, with the Z2 coupling equal to beta, as in the MC Z2 limit 0.4407.
- SU(3): Blum et al. eq. (1): S = sum beta_f(1 - Re Tr U/3) + beta_a(1 - |Tr U|^2/9). With |Tr U|^2 = chi_A + 1,
  beta_a|Tr U|^2/9 = (8/9) beta_a chi_A/8 + const, so gamma = (8/9) beta_a, beta = beta_f. The Z3 limit 0.67 is
  in beta_f = beta (Re Tr U/3 = cos(2 pi k/3) on the centre, as in our Z3).
- U(1): S = -sum(beta cos th + gamma cos 2th) (hep-lat/9606013 eq. 1) is exactly our Z_N action.

**Columns.** "our MF value" is the class ansatz of the discrete group, solved exactly (bisection, 1e-10),
checked against the traced general diagram where it is quoted (D, O and centre phases are class
functions; for Z12 at gamma=-0.2 the traced diagram enters a non-class phase and that value is quoted
first). "SU(2)/SU(3)/U(1) MF" is the same class ansatz for the continuous group (Haar quadrature;
U(1) = Z720), which separates the mean-field error from the discretisation error.
Relative deviation = (MF - MC)/MC for the discrete-group value.

**Freezing.** Only the part of a discrete-group diagram below its freezing line is a model of the
continuous group. The freezing lines drawn are a heuristic: the smallest non-central action gap
beta(1-fF) + gamma(1-fA) equal to its value at the Wilson-axis MC freezing coupling (BI 5.82(8),
Alexandru et al.; S1080 3.58-3.94; Z12 beta_c2 ~ 6). They are not MC data.

"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in (su2, su3, u1):
        f(rows)
    with open(OUT / "accuracy.md", "w") as fh:
        fh.write(PREAMBLE)
        fh.write("| feature | MC value | our MF value | rel. deviation | notes |\n|---|---|---|---|---|\n")
        for r in rows:
            fh.write("| " + " | ".join(r) + " |\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
