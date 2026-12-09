"""Overlay MC transition points (results/transitions.csv) on the MF phase diagram.

    python compare.py            # writes results/Z{N}_mc_vs_mf.png for N in the csv

transitions.csv columns: N,L,gamma,beta_lo,beta_hi,kind
  beta_lo, beta_hi: the two ends of the hysteresis loop (or of the crossover window);
  kind: conf-coul (confined -> Coulomb), coul-frozen (Coulomb -> frozen), conf-frozen (direct),
        flux (into the C-odd net-flux state), other.
"""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent / "general_mf" / "diagrams"
sys.path.insert(0, str(DIAG))
import postprocess as pp  # noqa: E402
import coulomb  # noqa: E402

MK = {"conf-coul": ("s", "#1b7837"), "coul-frozen": ("^", "#762a83"), "conf-frozen": ("D", "#e08214"),
      "flux": ("*", "#d6604d"), "other": ("x", "#444444")}
LBL = {"conf-coul": "MC: confined -> Coulomb", "coul-frozen": "MC: Coulomb -> frozen",
       "conf-frozen": "MC: confined -> frozen (single)", "flux": "MC: -> net-flux / C-odd", "other": "MC: other"}


def main():
    rows = list(csv.DictReader(open(HERE / "results" / "transitions.csv")))
    for N in sorted({int(r["N"]) for r in rows}):
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        Dg = pp.Diagram(f"Z{N}_adj0"); hand = Dg.draw(ax, ms=4)
        coulomb.draw_coulomb(ax, N, Dg)
        seen = set()
        for r in rows:
            if int(r["N"]) != N:
                continue
            lo, hi, g, k, L = float(r["beta_lo"]), float(r["beta_hi"]), float(r["gamma"]), r["kind"], int(r["L"])
            m, c = MK[k]
            off = 0.03 * (L - 6)                           # small vertical offset per L
            ax.plot([lo, hi], [g + off] * 2, "-", color=c, lw=2.2, alpha=0.8)
            ax.plot((lo + hi) / 2, g + off, m, color=c, mec="k", mew=0.5, ms=7 if k != "flux" else 10,
                    mfc=c if L == max(int(q["L"]) for q in rows if int(q["N"]) == N) else "white", zorder=6)
            seen.add(k)
        Ls = sorted({int(r["L"]) for r in rows if int(r["N"]) == N})
        hand = [h for h in hand if h.get_label() not in ("triple point (grid estimate)",)]
        from matplotlib.patches import Patch
        hand += [Patch(facecolor="none", edgecolor="#1a9850", hatch="////", label="MF Coulomb ($c_N/c_0<1/2d$)")]
        hand += [Line2D([], [], marker=MK[k][0], color=MK[k][1], mec="k", ls="-", label=LBL[k]) for k in MK if k in seen]
        hand += [Line2D([], [], ls="", label=f"filled: L={Ls[-1]}, open: L={Ls[0]}; bar = hysteresis")] if len(Ls) > 1 else []
        ax.legend(handles=hand, fontsize=6.5, loc="upper right", framealpha=0.9)
        ax.set_title(f"$\\mathbb{{Z}}_{N}$: MC transitions (L={','.join(map(str, Ls))}) on the MF diagram", fontsize=10)
        fig.tight_layout(); fig.savefig(HERE / "results" / f"Z{N}_mc_vs_mf.png", dpi=150); plt.close(fig)
        print("wrote", N)


if __name__ == "__main__":
    main()
