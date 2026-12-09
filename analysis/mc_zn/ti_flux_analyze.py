"""Analyse raw_ti/{ice,flux,flux7}_L*.npz from ti_flux.py.  f = lnZ / V (per site).

    python ti_flux_analyze.py 4 8
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
N = 8
LN = np.log(N)
LMAX, SMAX = 10.0, 3.0
E0 = 2 * np.cos(2 * np.pi / N) - np.cos(4 * np.pi / N)        # ray (2,-1) energy per plaquette, |n|=1
E7 = 7 * np.cos(2 * np.pi / N) - 3 * np.cos(4 * np.pi / N)


def blockerr(x, nb=20):
    b = x[: len(x) // nb * nb].reshape(nb, -1).mean(1)
    return b.std(ddof=1) / np.sqrt(nb)


def leg(d, pre):
    P1, P2, path = d[f"{pre}_P1"], d[f"{pre}_P2"], d[f"{pre}_path"]
    m1, m2 = P1.mean(1), P2.mean(1)
    e1 = np.array([blockerr(x) for x in P1]); e2 = np.array([blockerr(x) for x in P2])
    S1 = d[f"{pre}_S1"].mean(1)                                  # (P, 6) per-plane net flux
    return dict(b=path[:, 0], g=path[:, 1], m1=m1, m2=m2, e1=e1, e2=e2, S1=S1, H=d[f"{pre}_H"])


def cumint(r, upto_from, x, y_fn):
    """Trapezoid line integral of 6(<P1> db + <P2> dg) along the leg's path order, returned as
    cumulative array from point 0, with error (points treated as independent)."""
    db, dg = np.diff(r["b"]), np.diff(r["g"])
    inc = 3 * ((r["m1"][1:] + r["m1"][:-1]) * db + (r["m2"][1:] + r["m2"][:-1]) * dg)
    var = 9 * ((r["e1"][1:] ** 2 + r["e1"][:-1] ** 2) * db ** 2 + (r["e2"][1:] ** 2 + r["e2"][:-1] ** 2) * dg ** 2)
    return np.r_[0, np.cumsum(inc)], np.sqrt(np.r_[0, np.cumsum(var)])


def at(r, b, g):
    i = np.where((np.abs(r["b"] - b) < 1e-6) & (np.abs(r["g"] - g) < 1e-6))[0]
    assert len(i) == 1, (b, g)
    return i[0]


def lnZ_along(r, ref_point, ref_val, ref_err):
    """Return arrays f, df along r's points given f at one point of r."""
    I, E = cumint(r, None, None, None)
    k = at(r, *ref_point)
    f = ref_val + I - I[k]
    df = np.sqrt(ref_err ** 2 + (E - E[k]) ** 2)
    return f, df


def analyse(L):
    V = L ** 4
    res = {}
    ice = np.load(HERE / "raw_ti" / f"ice_L{L}.npz")
    flx = np.load(HERE / "raw_ti" / f"flux_L{L}.npz")
    f7p = HERE / "raw_ti" / f"flux7_L{L}.npz"
    gauge = (V + 3) / V * LN
    br = {}
    # ---- ice: reference lam = 0 -------------------------------------------------------------
    for pre in ("leg0", "leg1"):
        r = leg(ice, pre)
        f, df = lnZ_along(r, (0.0, 0.0), 4 * LN, 0.0)
        br[("ice", pre)] = (r, f, df)
    # ---- flux: reference lam = LMAX -----------------------------------------------------------
    for pre in ("leg0", "leg1"):
        r = leg(flx, pre)
        f, df = lnZ_along(r, (2 * LMAX, -LMAX), 6 * LMAX * E0 + gauge, 0.0)
        br[("flux", pre)] = (r, f, df)
    out = {}
    for name in ("ice", "flux"):
        for pre in ("leg0", "leg1"):
            r, f, df = br[(name, pre)]
            for (b, g) in ((4.0, -2.0), (6.0, -3.0)):
                k = at(r, b, g)
                out[(name, pre, b, g)] = (f[k], df[k], r["m1"][k], r["m2"][k], np.abs(r["S1"][k]).max())
    # ---- (7,-3) via beta-legs from (6,-3) -------------------------------------------------------
    for name, d in (("ice", ice), ("flux", flx)):
        f6 = np.mean([out[(name, p, 6.0, -3.0)][0] for p in ("leg0", "leg1")])
        e6 = max(out[(name, p, 6.0, -3.0)][1] for p in ("leg0", "leg1"))
        for pre in ("bleg0", "bleg1"):
            r = leg(d, pre)
            f, df = lnZ_along(r, (6.0, -3.0), f6, e6)
            k = at(r, 7.0, -3.0)
            out[(name, pre, 7.0, -3.0)] = (f[k], df[k], r["m1"][k], r["m2"][k], np.abs(r["S1"][k]).max())
            br[(name, pre)] = (r, f, df)
    if f7p.exists():
        d7 = np.load(f7p)
        for pre in ("leg0", "leg1"):
            r = leg(d7, pre)
            f, df = lnZ_along(r, (7 * SMAX, -3 * SMAX), 6 * SMAX * E7 + gauge, 0.0)
            k = at(r, 7.0, -3.0)
            out[("flux7", pre, 7.0, -3.0)] = (f[k], df[k], r["m1"][k], r["m2"][k], np.abs(r["S1"][k]).max())
            br[("flux7", pre)] = (r, f, df)
    return V, out, br


def main(Ls):
    lines = []
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for L in Ls:
        V, out, br = analyse(L)
        lines.append(f"## L = {L}  (V = {V}; f = lnZ/V; s = f - 6 e0(b,g) - ln N)")
        lines.append("| branch | leg | (b,g) | f | err | P1 | P2 | max|<sin>| plane |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for k, v in sorted(out.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
            lines.append(f"| {k[0]} | {k[1]} | ({k[2]:g},{k[3]:g}) | {v[0]:.5f} | {v[1]:.5f} | {v[2]:.4f} | {v[3]:.4f} | {v[4]:.3f} |")
        lines.append("")
        lines.append("| (b,g) | f_ice | f_flux | dF/V = f_ice - f_flux (>0: ice wins) |")
        lines.append("|---|---|---|---|")
        for (b, g) in ((4.0, -2.0), (6.0, -3.0), (7.0, -3.0)):
            pi = ("leg0", "leg1") if b != 7 else ("bleg0", "bleg1")
            fi = [out[("ice", p, b, g)][0] for p in pi]
            ff = [out[("flux", p, b, g)][0] for p in pi]
            ei = max(out[("ice", p, b, g)][1] for p in pi)
            ef = max(out[("flux", p, b, g)][1] for p in pi)
            hi, hf = abs(fi[0] - fi[1]) / 2, abs(ff[0] - ff[1]) / 2
            fI, fF = np.mean(fi), np.mean(ff)
            err = np.sqrt(ei ** 2 + ef ** 2 + hi ** 2 + hf ** 2)
            lines.append(f"| ({b:g},{g:g}) | {fI:.4f} ± {ei:.4f} (hyst {hi:.4f}) | {fF:.4f} ± {ef:.4f} (hyst {hf:.4f}) | "
                         f"{fI - fF:.4f} ± {err:.4f} |")
            if b == 7 and ("flux7", "leg0", b, g) in out:
                f7 = [out[("flux7", p, b, g)][0] for p in ("leg0", "leg1")]
                lines.append(f"| (7,-3) flux via ray s(7,-3) | | {np.mean(f7):.4f} (legs {f7[0]:.4f}, {f7[1]:.4f}) | "
                             f"{fI - np.mean(f7):.4f} |")
        lines.append("")
        # residual entropy along the ray
        for name, pre, c in (("ice", "leg0", "C0"), ("ice", "leg1", "C1"), ("flux", "leg0", "C3"), ("flux", "leg1", "C2")):
            r, f, df = br[(name, pre)]
            lam = r["b"] / 2
            s = f - 6 * lam * E0 - LN
            ls = "-" if L == Ls[0] else "--"
            ax[0].plot(lam, s, ls, color=c, label=f"{name} {pre} L={L}")
            ax[1].plot(lam, 2 * r["m1"] - r["m2"], ls, color=c, label=f"{name} {pre} L={L}")
            ax[2].plot(lam, np.abs(r["S1"]).max(1), ls, color=c, label=f"{name} {pre} L={L}")
    ax[0].set_ylabel("s = lnZ/V - 6 lam e0 - ln N"); ax[0].set_ylim(-0.5, 4 * LN + 0.2)
    ax[1].set_ylabel("<2 P1 - P2>"); ax[2].set_ylabel("max plane |<sin theta_p>|")
    for a in ax:
        a.set_xlabel("lam  [(beta,gamma) = lam (2,-1)]"); a.axvline(2, color="k", lw=0.5); a.axvline(3, color="k", lw=0.5)
    ax[0].legend(fontsize=6)
    fig.tight_layout()
    (HERE / "results").mkdir(exist_ok=True)
    fig.savefig(HERE / "results" / "ti_flux.png", dpi=120)
    print("\n".join(lines))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
