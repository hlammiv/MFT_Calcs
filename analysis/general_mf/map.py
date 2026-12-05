import sys, os, pickle, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, str(__import__("pathlib").Path(HERE).parents[1] / "core"))
from general_mf import match, GenMF; from mft_fast import Group
RANGES = {"BT": (10, -12, 4), "BO": (10, -12, 4), "BI": (12, -14, 4), "S108": (16, -20, 6), "S216": (16, -20, 6), "S648": (16, -20, 6), "S1080": (16, -20, 6)}
NB, NG, NS = int(os.environ.get("NB",16)), int(os.environ.get("NG",17)), int(os.environ.get("NS",24))
_cache = {}
def setup(name):
    if name not in _cache:
        r = match(name); _cache[name] = (GenMF(r["DF"], r["DA"]), Group(name), r)
    return _cache[name]
def row(args):
    name, b = args
    gm, g, r = setup(name); bmax, glo, ghi = RANGES[name]
    GS = np.linspace(glo, ghi, NG); R = g.solve([b], GS)
    fF = np.real(np.trace(r["DF"], axis1=1, axis2=2)) / gm.nF; fA = np.real(np.trace(r["DA"], axis1=1, axis2=2)) / gm.nA
    rng = np.random.default_rng(int(b * 100) + len(name)); out = []
    for j, ga in enumerate(GS):
        Fr = R["F"][0, j]; best = (Fr, None)
        th0 = R["h"][0, j] * fF + R["k"][0, j] * fA
        for th in [th0 + rng.normal(0, 0.5, gm.n)] + gm.starts(rng, NS, 6 * max(b, abs(ga)) + 2):
            F, x = gm.minimize(th, b, ga)
            if F < best[0]: best = (F, x)
        p = None if best[1] is None else np.exp(best[1] - best[1].max()); p = None if p is None else p / p.sum()
        out.append((ga, Fr, best[0], None if p is None else np.sort(p)[::-1][:6]))
    return name, b, out
if __name__ == "__main__":
    names = sys.argv[1:]
    jobs = [(n, b) for n in names for b in np.linspace(0.5, RANGES[n][0], NB)]
    res = {}
    with Pool(int(os.environ.get("NP",19))) as pool:
        for n, b, out in pool.imap_unordered(row, jobs): res[(n, b)] = out
    pickle.dump(res, open(f"{HERE}/map_{'_'.join(names)}.pkl", "wb"))
    for n in names:
        rows = [(b, o) for (nn, b), o in sorted(res.items()) if nn == n]
        dF = np.array([[x[1] - x[2] for x in o] for b, o in rows])
        bad = [(round(b, 2), round(o[j][0], 2), f"{dF[i, j]:.2e}") for i, (b, o) in enumerate(rows) for j in range(NG) if dF[i, j] > 1e-6]
        print(f"{n}: max dF = {dF.max():.3e}; points with dF>1e-6: {len(bad)}/{dF.size}", bad[:12], flush=True)
