"""Independent check that a traced diagram holds global minima.

    python spotcheck.py BASE [--np N] [--frac 0.15] [--seed 0]

The scan and the tracer only compare states that the scan found somewhere; a phase that no start
reached is invisible to both. Here a sample of grid points (every point next to a boundary plus a
random fraction of the interior) is re-minimized from fresh starts that do not come from the scan:
  - random sources (GenMF.starts),
  - weight spread uniformly on subgroups (up to MAXH of them, at three strengths),
  - one representative state from every phase region of the diagram (so a phase can be tested far
    from where it was found).
A point fails if a start finds F lower than the stored minimum by more than TOL; the report says
whether the better state is in another phase. Writes results/BASE_spotcheck.json, and the better
states to results/BASE_spot_states.pkl, which `trace.py --resume` starts from.
"""
import argparse, json, os, pickle, sys
from pathlib import Path
import numpy as np
from multiprocessing import Pool

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2] / "core"))
import diagram as dg  # noqa: E402
import trace as tr  # noqa: E402

TOL = 1e-3
MAXH = 20
N_RANDOM = 16


def _init(name, adj, reps, seed):
    global REPS, RNG
    tr._init(name, adj)
    REPS = reps; RNG = np.random.default_rng(seed)


def check(p):
    S = dg.S
    b, ga = p["beta"], p["gamma"]
    starts = list(REPS)
    Hs = S.Hs if len(S.Hs) <= MAXH else [S.Hs[k] for k in RNG.choice(len(S.Hs), MAXH, replace=False)]
    for H in Hs:
        m = np.isin(np.arange(S.n), H)
        starts += [s * m for s in (3.0, 8.0, 15.0)]
    starts += S.gm.starts(RNG, N_RANDOM, 6 * max(b, abs(ga)) + 2)
    best = (p["F"], p["x"])
    for th in starts:
        F, x = S.minimize(th + RNG.normal(0, 0.05, S.n), b, ga)
        if F < best[0]:
            best = (F, x)
    gain = p["F"] - best[0]
    c0 = tr.category(p["x"], b, ga); c1 = tr.category(best[1], b, ga)
    return dict(beta=b, gamma=ga, gain=float(gain), stored=str(c0), found=str(c1), n_starts=len(starts), x=best[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("--np", type=int, default=4)
    ap.add_argument("--frac", type=float, default=0.15); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    name, adj = a.base.rsplit("_adj", 1); adj = int(adj)
    rows = pickle.load(open(HERE / "results" / f"{a.base}_trace.pkl", "rb"))["rows"]
    tr._init(name, adj)
    cats = [[tr.category(p["x"], p["beta"], p["gamma"]) for p in r] for r in rows]
    nb, ng = len(rows), len(rows[0])
    rng = np.random.default_rng(a.seed)
    pts, reps, seen = [], [], set()
    for i in range(nb):
        for j in range(ng):
            c = cats[i][j]
            if c not in seen:            # first point of each category: a representative state
                seen.add(c); reps.append(rows[i][j]["x"])
            nbr = {cats[k][l] for k in range(max(0, i - 1), min(nb, i + 2)) for l in range(max(0, j - 1), min(ng, j + 2))}
            if len(nbr) > 1 or rng.random() < a.frac:
                pts.append(rows[i][j])
    print(a.base, f"{len(pts)} points, {len(reps)} representative states", flush=True)
    out, step = [], max(1, len(pts) // 10)
    with Pool(a.np, initializer=_init, initargs=(name, adj, reps, a.seed)) as P:
        for o in P.imap_unordered(check, pts, chunksize=1):   # order does not matter: results carry (beta, gamma)
            out.append(o)
            if len(out) % step == 0:
                print(a.base, f"{len(out)}/{len(pts)} points checked", flush=True)
    bad = [o for o in out if o["gain"] > TOL]
    # better states, for `trace.py --resume` to start from
    pickle.dump([dict(beta=o["beta"], gamma=o["gamma"], F=None, x=o["x"]) for o in bad],
                open(HERE / "results" / f"{a.base}_spot_states.pkl", "wb"))
    for o in out:
        o.pop("x")
    moved = [o for o in bad if o["stored"] != o["found"]]
    json.dump(dict(points=len(out), worse=len(bad), other_phase=len(moved), worst=sorted(bad, key=lambda o: -o["gain"])[:20]),
              open(HERE / "results" / f"{a.base}_spotcheck.json", "w"), indent=1)
    print(a.base, f"spotcheck: {len(out)} points, {len(bad)} with a lower minimum (> {TOL}), {len(moved)} of them in another phase;"
          f" largest gain {max([o['gain'] for o in out] + [0]):.3g}", flush=True)


if __name__ == "__main__":
    main()
