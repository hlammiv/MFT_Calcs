"""Multi-panel phase-diagram figures (one shared legend per figure) from the traced diagrams.

    python panels.py [zn|su2su3|su4 ...]      # default: all three

Writes figures/panels/FIG.{png,pdf}. A diagram whose results are not available yet (2_A7 while its
scan runs) is drawn as an empty panel saying so.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import postprocess as pp  # noqa: E402

FIGS = {
    "zn": (3, 4, [f"Z{n}_adj0" for n in range(2, 13)]),
    "su2su3": (2, 4, ["BT_adj0", "BO_adj0", "BI_adj0", None, "S108_adj0", "S216_adj0", "S648_adj0", "S1080_adj0"]),
    "su4": (4, 4, ["A5_adj0", "A5_adj2", "A5_d_C8_adj0", "A5_d_C8_adj1", "A5_d_C8_adj2", "C4_6_S5_adj0",
                   "C4_6_S5_adj1", "C4_6_S5_adj2", "SL2_9_d_C2_adj0", "SL2_9_d_C2_adj1", "SL2_9_d_C2_d_C2_adj0",
                   "SL2_9_d_C2_d_C2_adj1", "2_A7_adj0"]),
}


def available(base):
    return (HERE / "results" / f"{base}_trace.pkl").exists()


def make(fig_name):
    nr, nc, bases = FIGS[fig_name]
    fig, axs = plt.subplots(nr, nc, figsize=(3.0 * nc, 2.5 * nr))
    axs = axs.ravel()
    hand, seen, letter = [], set(), 0
    for k, ax in enumerate(axs):
        base = bases[k] if k < len(bases) else None
        if base is None:
            ax.axis("off"); continue
        if not available(base):
            letter += 1
            ax.text(0.5, 0.5, f"{base.replace('_adj0', '')}\n(scan running)", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([]); continue
        D = pp.Diagram(base)
        for h in D.draw(ax, ms=3.5):
            if h.get_label() not in seen:
                seen.add(h.get_label()); hand.append(h)
        ax.set_title(f"({chr(97 + letter)}) " + D.title(), fontsize=8); letter += 1
        ax.tick_params(labelsize=6.5); ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
        print(fig_name, base, flush=True)
    # phases first (patches), then line and marker styles; legend in the first empty cell
    phases = [h for h in hand if not hasattr(h, "get_linestyle") or h.__class__.__name__ == "Patch"]
    rest = [h for h in hand if h not in phases]
    phases.sort(key=lambda h: (h.get_label() not in pp.FIXED, h.get_label()))
    empty = [ax for k, ax in enumerate(axs) if k >= len(bases) or bases[k] is None]
    if empty:
        empty[0].legend(handles=phases + rest, loc="center", fontsize=7, frameon=False)
    else:
        fig.legend(handles=phases + rest, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout()
    out = HERE / "figures" / "panels"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{fig_name}.png", dpi=200); fig.savefig(out / f"{fig_name}.pdf"); plt.close(fig)


if __name__ == "__main__":
    for f in sys.argv[1:] or list(FIGS):
        make(f)
