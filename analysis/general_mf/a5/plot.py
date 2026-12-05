import json, pickle, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
D = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
OLD = {0: dict(kink=(6.940, -4.250), C=(7.437, -4.786), clem=(8.43, -5.79)), 2: dict(kink=(5.007, -2.307), C=(5.322, -2.654), clem=(6.78, -4.16))}
TITLE = {0: r"A$_5$, adjoint $3^{(0)}$ (same for $3^{(1)}$)", 2: r"A$_5$, adjoint $5^{(0)}$"}
FILL = {"D": "#eeeeee", "O": "#dbe7f5", "A4": "#f6e3c8", "Z3": "#dcefd9"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, adj in zip(axes, (0, 2)):
    E = pickle.load(open(f"{D}/results/edges_{adj}.pkl", "rb"))["edges"]; TP = json.load(open(f"{D}/results/triple_{adj}.json"))
    pts = lambda a, b: np.array(sorted(e["P"] for w, e in E if e["P"] is not None and set(e["labs"]) == {a, b}))
    bA, gT = TP["D/A4/O"]
    DO = pts(1, 60); DO = np.vstack([DO[DO[:, 0] < bA], [bA, gT]])
    OB = np.vstack([[bA, gT], *[p for p in np.vstack([pts(1, 12), pts(1, 3)] if adj == 2 else [pts(1, 12)]) if p[0] > bA]]); OB = OB[np.argsort(OB[:, 0])]
    gDO = lambda b: np.interp(b, DO[:, 0], DO[:, 1]); gOB = lambda b: np.interp(b, OB[:, 0], OB[:, 1])
    if adj == 2:
        bZ, gZ = TP["A4/Z3/O"]; AZ = pts(3, 12); AZ = np.vstack([[bZ, gZ], AZ[AZ[:, 0] > bZ]]); AZ = AZ[np.argsort(AZ[:, 0])]
        gAZ = lambda b: np.interp(b, AZ[:, 0], AZ[:, 1])
    B, G = np.meshgrid(np.linspace(0, 14, 1401), np.linspace(-14, 4, 1801), indexing="ij")
    L = np.where(B < bA, np.where(G < gDO(B), 0, 1), np.where(G > gOB(B), 1, 2))
    if adj == 2: L = np.where((L == 2) & (B > bZ) & (G > gAZ(B)), 3, L)
    ax.pcolormesh(B, G, L, cmap=ListedColormap([FILL["D"], FILL["O"], FILL["A4"], FILL["Z3"]]), vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True)
    k = dict(color="k", lw=1.6)
    ax.plot(DO[:, 0], DO[:, 1], **k); ax.plot([bA, bA], [-14, gT], **k); ax.plot(OB[:, 0], OB[:, 1], **k)
    if adj == 2: ax.plot(AZ[:, 0], AZ[:, 1], **k); ax.plot(bZ, gZ, "ko", ms=6, zorder=5)
    ax.plot(bA, gT, "ko", ms=6, zorder=5)
    R = json.load(open(f"{D}/results/ridge_fine_{adj}.json"))
    for key, ls in (("kink", "--"), ("C", ":")):
        r = np.array([(x["beta"], x[key]) for x in R if x["kink"] is not None and abs(x["kink"] - x["C"]) > 1e-3])
        ax.plot(r[:, 0], r[:, 1], color="#555555", ls=ls, lw=1.1, label=f"class-ansatz ridge ({key})")
    for key, m in (("kink", "s"), ("C", "^"), ("clem", "D")):
        ax.plot(*OLD[adj][key], m, mfc="none", mec="#b03030", ms=7, mew=1.4, label={"kink": "old $T_p$ (kink)", "C": "old $T_p$ ($C$)", "clem": "old $T_p$ (Clement)"}[key])
    for txt, (x, y) in {"disordered": (1.6, -7), "ordered": (9.5, 1.5), r"A$_4$ phase": (9.0, -11.5)}.items(): ax.text(x, y, txt, ha="center", fontsize=11)
    if adj == 2: ax.text(11.4, -8.1, "Z₃ phase", ha="center", va="center", fontsize=11, rotation=-24)
    ax.set_xlim(0, 14); ax.set_ylim(-14, 4); ax.set_xlabel(r"$\beta$"); ax.set_title(TITLE[adj], fontsize=11)
axes[0].set_ylabel(r"$\gamma$"); axes[1].legend(loc="lower left", fontsize=8, framealpha=0.9)
fig.tight_layout(); fig.savefig(f"{D}/figures/A5_phase_diagram.png", dpi=160); fig.savefig(f"{D}/figures/A5_phase_diagram.pdf")
