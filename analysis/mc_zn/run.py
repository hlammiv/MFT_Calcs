"""Thermal cycles at fixed gamma.

    python run.py PLAN NPROC [PART NPARTS]     # runs jobs PART::NPARTS of PLAN with NPROC processes

Each job is one Markov chain: start (hot / cold / flux) at one end of the beta path, step beta up
(hot) or down (cold, flux), then reverse along the same chain. At every beta: NTH thermalization
sweeps, then NME sweeps with a measurement every 2nd. Output: raw/<tag>.npz with
beta (P,), leg (P,) 0 = first leg, 1 = return leg, obs (P, NME/2, len(NAMES)).
"""
import os, sys, time, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mc import ZN, names  # noqa: E402

OUT = Path(__file__).resolve().parent / "raw"
GAMMAS = [1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0]


def plans(name):
    J = []
    if name == "z2check":
        b = np.round(np.arange(0.30, 0.601, 0.01), 3)
        for L in (4, 6):
            for st in ("hot", "cold"):
                J.append(dict(N=2, L=L, gamma=0.0, start=st, betas=b, nth=200, nme=400))
        b = np.round(np.arange(0.70, 1.051, 0.01), 3)
        J.append(dict(N=4, L=6, gamma=0.0, start="hot", betas=b, nth=200, nme=400))
    if name == "main":
        b = np.round(np.arange(0.05, 4.001, 0.05), 3)
        for N, Ls in ((4, (4, 6)), (6, (4, 6)), (8, (4, 8))):
            for L in Ls:
                for g in GAMMAS:
                    for st in ("hot", "cold", "flux"):
                        if st == "flux" and (g >= 0 or (L * L) % N):
                            continue
                        J.append(dict(N=N, L=L, gamma=g, start=st, betas=b, nth=100, nme=200))
        J.sort(key=lambda j: -j["L"])          # big lattices first
    if name.startswith("ext_"):              # large-beta extension at negative gamma (flux question)
        b = np.round(np.arange(2.0, 7.001, 0.1), 3)
        small = name == "ext_small"
        for N, L in ((4, 4), (8, 4), (4, 6), (6, 6), (8, 8)):
            if (L == 4) != small:
                continue
            for g in (-1.0, -1.5, -2.0, -3.0):
                for st in ("hot", "cold", "flux"):
                    J.append(dict(N=N, L=L, gamma=g, start=st, betas=b, nth=100, nme=200))
        J.sort(key=lambda j: -j["L"])
    if name == "extra":
        b = np.round(np.arange(0.05, 4.001, 0.05), 3)
        for N, L in ((6, 6), (8, 4), (4, 6)):
            for g in (-0.25, -0.75, -3.0):
                for st in ("hot", "cold", "flux"):
                    J.append(dict(N=N, L=L, gamma=g, start=st, betas=b, nth=100, nme=200))
    return J


def tag(j):
    return f"N{j['N']}_L{j['L']}_g{j['gamma']:+.2f}_{j['start']}_b{j['betas'][0]:.2f}-{j['betas'][-1]:.2f}"


def run(j):
    t0 = time.time()
    out = OUT / (tag(j) + ".npz")
    if out.exists():
        return tag(j), 0.0
    b = np.asarray(j["betas"], float)
    path = np.concatenate([b, b[::-1]]) if j["start"] == "hot" else np.concatenate([b[::-1], b])
    leg = np.r_[np.zeros(len(b), int), np.ones(len(b), int)]
    seed = zlib.crc32(tag(j).encode())
    z = ZN(j["N"], j["L"], path[0], j["gamma"], seed=seed)
    {"hot": z.hot, "cold": z.cold, "flux": z.flux}[j["start"]]()
    obs = np.zeros((len(path), j["nme"] // 2, len(names(j["N"]))), np.float32)
    for i, be in enumerate(path):
        z.set_coupling(be, j["gamma"])
        for _ in range(j["nth"]):
            z.sweep()
        for m in range(j["nme"]):
            z.sweep()
            if m % 2:
                obs[i, m // 2] = z.measure()
    tmp = OUT / (tag(j) + ".tmp.npz")
    np.savez(tmp, beta=path, leg=leg, obs=obs, N=j["N"], L=j["L"], gamma=j["gamma"], start=j["start"],
             names=np.array(names(j["N"])))
    os.replace(tmp, out)
    return tag(j), time.time() - t0


if __name__ == "__main__":
    plan, nproc = sys.argv[1], int(sys.argv[2])
    part, nparts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    OUT.mkdir(exist_ok=True)
    J = plans(plan)[part::nparts]
    print(f"{len(J)} jobs", flush=True)
    with Pool(nproc) as P:
        for t, dt in P.imap_unordered(run, J):
            print(f"{t} {dt:.0f}s", flush=True)
