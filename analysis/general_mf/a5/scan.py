"""Global general-MF minimum of A5 on a (beta, gamma) grid, with phase labels."""
import sys, os, pickle, numpy as np
from multiprocessing import Pool
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "core"))
from general_mf import match, GenMF
from mft_fast import Group
ADJ = int(os.environ.get("ADJ", 0))
r = match("A5", ADJ); gm = GenMF(r["DF"], r["DA"]); DF = r["DF"]; n = gm.n
key = lambda m: tuple(np.round(m, 5).ravel().view(float))
idx = {key(m): i for i, m in enumerate(DF)}
MUL = np.array([[idx[key(DF[i] @ DF[j])] for j in range(n)] for i in range(n)])
def closure(gens):
    S = {0} | set(gens); ch = True
    while ch:
        new = {MUL[a, b] for a in S for b in S} - S; ch = bool(new); S |= new
    return frozenset(S)
trF = np.round(np.real(np.trace(DF, axis1=1, axis2=2)), 4)
subs = {}
for a in range(n):
    for b in range(a, n):
        H = closure([a, b]); sig = (len(H), tuple(sorted(trF[list(H)])))
        subs.setdefault(sig, H)
SUBS = sorted(subs.values(), key=len)
fF = np.real(np.trace(DF, axis1=1, axis2=2)) / gm.nF; fA = np.real(np.trace(r["DA"], axis1=1, axis2=2)) / gm.nA
g = Group("A5", adj_idx=ADJ)
def label(x):
    p = np.exp(x - x.max()); p /= p.sum(); top = (p >= p.max() * (1 - 1e-3)).sum()
    M = np.einsum("g,gij->ij", p, DF); A = np.einsum("g,gij->ij", p, r["DA"])
    return int(top), np.linalg.svd(M, compute_uv=False), np.linalg.svd(A, compute_uv=False)
def point(args):
    b, ga, extra = args
    rng = np.random.default_rng(int(1000 * b + 7 * ga) % 2**31)
    R = g.solve([b], [ga]); th0 = R["h"][0, 0] * fF + R["k"][0, 0] * fA
    S = [th0, np.zeros(n)] + [s * np.isin(np.arange(n), list(H)) for H in SUBS for s in (3, 10)] + gm.starts(rng, 12, 6 * max(b, abs(ga)) + 2) + list(extra)
    sols = []
    for th in S:
        F, x = gm.minimize(th + rng.normal(0, 0.05, n), b, ga); sols.append((F, x))
    sols.sort(key=lambda s: s[0])
    return b, ga, R["F"][0, 0], sols[0][0], sols[0][1]
if __name__ == "__main__":
    print("subgroup classes:", [len(H) for H in SUBS])
    bs = np.linspace(0.25, 14, int(os.environ.get("NB", 56))); gs = np.linspace(-14, 4, int(os.environ.get("NG", 73)))
    with Pool(19) as P:
        out = P.map(point, [(b, ga, []) for b in bs for ga in gs], chunksize=4)
    pickle.dump(dict(bs=bs, gs=gs, out=out), open(f"{os.path.dirname(__file__)}/results/scan_{ADJ}.pkl", "wb"))
    from collections import Counter
    print(Counter(label(o[4])[0] for o in out))
