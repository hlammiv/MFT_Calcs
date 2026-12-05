"""Z_N: ridge-meets-line triple points (N=5..12) and the exact three-phase points of even N.
Usage: python run_zn.py OUT.json"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
from mft_fast import Group
from phase_structure import ridge_triple_point

def ridge(a):
    N, key = a
    r = ridge_triple_point(Group(f"Z{N}"), key, (0.9, 2.4), (-2.0, 1.6), 0.6, nb=16, xtol=1e-4)
    return f"Z{N}_{key}", {"beta": r["beta"], "gamma": r["gamma"]}

def exact_even(N):
    """Disordered, Z_{N/2}-ordered (h=0, k>0) and fully ordered phases coexist. On h=0, F does not
    depend on beta, so gamma is beta_c of Z_{N/2}; beta then follows from a 1D root."""
    g = Group(f"Z{N}")
    def F(h, k, b, ga):
        h, k, F, ok = g.newton(np.array([h]), np.array([k]), np.array([b]), np.array([ga]))
        return F[0], h[0], k[0], ok[0]
    def root(f, xs):
        v = np.array([f(x) for x in xs])
        for i in range(len(xs) - 1):
            if np.isfinite(v[i]) and np.isfinite(v[i + 1]) and v[i] * v[i + 1] < 0:
                return brentq(f, xs[i], xs[i + 1], xtol=1e-13)
    def fg(ga):
        Fz, h, k, ok = F(0, 6 * ga, 0, ga)
        return Fz - F(0, 0, 0, ga)[0] if ok and abs(k) > 1e-3 else np.nan
    gc = root(fg, np.linspace(0.3, 1.5, 241))
    def fb(b):
        Fo, h, k, ok = F(6 * b, 6 * gc, b, gc)
        return Fo - F(0, 0, b, gc)[0] if ok and abs(h) > 1e-3 else np.nan
    return f"Z{N}_exact", {"beta": root(fb, np.linspace(0.3, 1.5, 241)), "gamma": gc}

if __name__ == "__main__":
    with Pool(14) as p:
        res = dict(p.map(ridge, [(N, k) for N in range(4, 13) for k in ("kink", "C")]))
    res.update(dict(exact_even(N) for N in (4, 6, 8)))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
