"""LaTeX table of the phases beyond the class ansatz (subgroup and non-class phases) and of every
triple point, from results/summary.json (written by postprocess.py).

    python phase_table.py            # writes results/phase_table.tex

Triple points of the solved kind are quoted to three decimals; grid estimates to the grid spacing,
marked with a dagger. Non-class phases that only form a thin layer along a boundary (THIN) are marked
with a double dagger.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = (["BT", "BO", "BI"], ["S108", "S216", "S648", "S1080"],
         ["A5", "A5_d_C8", "C4_6_S5", "SL2_9_d_C2", "SL2_9_d_C2_d_C2", "2_A7"])
TEX = {"BT": r"$\mathbb{BT}$", "BO": r"$\mathbb{BO}$", "BI": r"$\mathbb{BI}$", "S108": r"$\Sigma(36\times3)$",
       "S216": r"$\Sigma(72\times3)$", "S648": r"$\Sigma(216\times3)$", "S1080": r"$\Sigma(360\times3)$",
       "A5": r"$A_5$", "A5_d_C8": r"$A_5\rtimes C_8$", "C4_6_S5": r"$C_{4\cdot6}S_5$",
       "SL2_9_d_C2": r"$SL(2,9)\rtimes C_2$", "SL2_9_d_C2_d_C2": r"$SL(2,9)\rtimes(C_2\times C_2)$", "2_A7": r"$2\cdot A_7$"}
# non-class phases that only appear as a layer one or two grid spacings thick along a boundary
THIN = {"A5_d_C8_adj2", "S216_adj0"}


def short(ph):
    if ph == "disordered":
        return "D"
    if ph == "ordered":
        return "O"
    if ph.startswith("non-class"):
        return "NC"
    centre = "(centre)" in ph
    h = ph.replace("links on ", "").replace(" (centre)", "")
    h = {"Z2": "Z_2", "Z3": "Z_3", "Z4": "Z_4", "Q8": "Q_8", "A4": "A_4", "S3": "S_3"}.get(h, h)
    h = h.replace("Z_", r"\mathbb{Z}_")
    return f"${h}" + ("^c$" if centre else "$")


def main():
    S = json.load(open(HERE / "results" / "summary.json"))
    rows = []
    for block in ORDER:
        for name in block:
            for b in sorted(k for k in S if k.rsplit("_adj", 1)[0] == name):
                s = S[b]
                extra = [short(p["name"]) + ("$^\\ddagger$" if p["name"].startswith("non-class") and b in THIN else "")
                         for p in sorted(s["phases"], key=lambda p: (p["name"].startswith("non-class"), "(centre)" not in p["name"], p["name"]))
                         if p["name"] not in ("disordered", "ordered")]
                tps = []
                for t in sorted(s["triple_points"], key=lambda t: t["beta"]):
                    ph = "/".join(short(p) for p in t["phases"])
                    if t["exact"]:
                        tps.append(f"$({t['beta']:.3f},\\,{t['gamma']:.3f})$ {ph}")
                    else:
                        tps.append(f"$({t['beta']:.1f},\\,{t['gamma']:.1f})^\\dagger$ {ph}")
                lab = s.get("adjoint_label", "")
                adj = f"${lab}$" if isinstance(lab, str) and "^" in lab else "--"
                rows.append((TEX[name], adj, ", ".join(extra) or "--", tps))
        rows.append(None)
    out = [r"\begin{table*}", r"\centering",
           r"\caption{Phases of the general mean field beyond the class ansatz, and all triple points $(\beta,\gamma)$ in the "
           r"scanned window. D: disordered; O: ordered (class ansatz); NC: non-class ordered; a subgroup $H$: links "
           r"concentrated on $H$ ($^c$: central). $^\dagger$Grid estimate, accurate to one grid spacing. $^\ddagger$Only a layer one to two grid spacings thick along "
           r"the boundary between the subgroup phase and O. Phases were found "
           r"by minimization from generic, subgroup and neighbouring starts; a phase reached from none of these would not appear.}",
           r"\label{tab:phases}", r"\begin{tabular}{@{}lllp{0.5\textwidth}@{}}", r"\hline\hline",
           r"Group & Adjoint & Phases beyond D, O & Triple points \\", r"\hline"]
    for r in rows[:-1]:
        if r is None:
            out.append(r"\hline"); continue
        g, adj, ex, tps = r
        # ragged right in the p column without the array package; \raggedright redefines \\ there
        out.append(f"{g} & {adj} & {ex} & \\raggedright {'; '.join(tps)} \\tabularnewline")
    out += [r"\hline\hline", r"\end{tabular}", r"\end{table*}"]
    (HERE / "results" / "phase_table.tex").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
