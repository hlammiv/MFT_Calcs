"""Reduce raw/*.npz chains to per-beta observables and draw thermal-cycle figures.

    python analyze.py                 # figures results/cycles_N{N}_L{L}.png, table results/points.csv

Per beta point (averaged over the measurements of that point):
  P1 = <cos theta_p>, P2 = <cos 2 theta_p>
  C  = 6 V var(beta P1 + gamma P2)          (specific heat per plaquette from the config-level action)
  Y  = helicity modulus per plane, beta <c1> + 4 gamma <c2> - V <(beta s1 + 2 gamma s2)^2>  (V = L^4),
       averaged over the 6 planes: the response of ln Z to a uniform background field added to
       theta_p in one plane. > 0 in the Coulomb (massless photon) and frozen phases, -> 0 in the
       confined phase.
  Phi = < mean_planes | plane average of sin theta_p | >     (C-odd net flux)
  X22 = Creutz ratio -ln(W22 W11 / W12^2)
  f0  = fraction of plaquettes with theta_p = 0
  Phin = Phi / sqrt(<sin^2 theta_p>/V): the flux in units of its no-order noise (about 0.8 without
       net flux, about sqrt(V) |<sin theta>| with a net flux)
  Q   = 4 (beta + 4 gamma)(1 - P1): photon equipartition. Gaussian (massless, U(1)-like) plaquette
       fluctuations about theta = 0 with stiffness beta_eff = beta + 4 gamma give 1 - <cos> = 1/(4 beta_eff),
       so Q ~ 1 in a Coulomb phase, Q -> 0 exponentially in the frozen (Z_N-ordered) phase, Q >> 1 when
       confined. Meaningful only where the plaquette is centred on theta = 0.
"""
import glob, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load(f):
    d = np.load(f, allow_pickle=False)
    o = d["obs"].astype(float); L = int(d["L"]); V = L**4; g = float(d["gamma"]); b = d["beta"]
    c1, c2, s1, s2 = o[..., 0:6], o[..., 6:12], o[..., 12:18], o[..., 18:24]
    f0, W11, W12, W22 = o[..., 24], o[..., 25], o[..., 26], o[..., 27]
    B = b[:, None]
    act = B * c1.mean(-1) + g * c2.mean(-1)
    Y = (B[..., None] * c1 + 4 * g * c2).mean(1) - V * ((B[..., None] * s1 + 2 * g * s2) ** 2).mean(1)
    with np.errstate(all="ignore"):
        X22 = -np.log(np.clip(W22.mean(1), 1e-12, None) * W11.mean(1) / W12.mean(1) ** 2)
        X11 = -np.log(np.clip(W11.mean(1), 1e-12, None))
    return dict(N=int(d["N"]), L=L, gamma=g, start=str(d["start"]), beta=b, leg=d["leg"],
                P1=c1.mean((1, 2)), P2=c2.mean((1, 2)), C=6 * V * act.var(1), Y=Y.mean(-1),
                Phi=np.abs(s1).mean(-1).mean(1), Phi2=np.abs(s2).mean(-1).mean(1),
                Phin=np.abs(s1).mean(-1).mean(1) / np.sqrt(np.clip(1 - c2.mean((1, 2)), 1e-9, None) / (2 * V)),
                Q=4 * (b + 4 * g) * (1 - c1.mean((1, 2))),
                X22=X22, X11=X11, f0=f0.mean(1),
                # per-plane flux signs at the end of each point (for flux-pattern diagnostics)
                s1=s1.mean(1))


def all_runs(pattern="N*_L*"):
    return [load(f) for f in sorted(glob.glob(str(HERE / "raw" / f"{pattern}.npz")))]


OBS = ["P1", "P2", "C", "Y", "Phin", "Q", "X22", "f0"]
STY = {("hot", 0): ("C3", "-", "hot, up"), ("hot", 1): ("C3", ":", "hot, back down"),
       ("cold", 0): ("C0", "-", "cold, down"), ("cold", 1): ("C0", ":", "cold, back up"),
       ("flux", 0): ("C2", "-", "flux, down"), ("flux", 1): ("C2", ":", "flux, back up")}


def figure(N, L, runs, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = [r for r in runs if r["N"] == N and r["L"] == L]
    gs = sorted({r["gamma"] for r in R}, reverse=True)
    if not gs:
        return
    fig, ax = plt.subplots(len(gs), len(OBS), figsize=(2.6 * len(OBS), 1.9 * len(gs)), squeeze=False)
    for i, g in enumerate(gs):
        for r in R:
            if r["gamma"] != g:
                continue
            for lg in (0, 1):
                m = r["leg"] == lg
                c, ls, lab = STY[(r["start"], lg)]
                for k, o in enumerate(OBS):
                    y = r[o][m]
                    ax[i, k].plot(r["beta"][m], y, ls, color=c, lw=1, label=lab if (i == 0 and k == 0) else None)
        for k, o in enumerate(OBS):
            ax[i, k].set_title(f"{o}, gamma={g:+.2f}", fontsize=7); ax[i, k].tick_params(labelsize=6)
            if o == "X22":
                ax[i, k].set_ylim(-0.1, 3)
            if o == "Y":
                ax[i, k].set_ylim(-4, 8)
            if o == "Q":
                ax[i, k].set_ylim(-0.2, 2.5); ax[i, k].axhline(1, color="0.6", lw=0.5)
            if o == "Phin":
                ax[i, k].set_yscale("log"); ax[i, k].axhline(0.8, color="0.6", lw=0.5)
    fig.legend(loc="upper center", ncol=6, fontsize=7)
    fig.suptitle(f"Z{N}, L={L}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(out, dpi=110); plt.close(fig)


if __name__ == "__main__":
    runs = all_runs(sys.argv[1] if len(sys.argv) > 1 else "N*_L*")
    (HERE / "results").mkdir(exist_ok=True)
    for N, L in sorted({(r["N"], r["L"]) for r in runs}):
        figure(N, L, runs, HERE / "results" / f"cycles_N{N}_L{L}.png")
        print("fig", N, L)
