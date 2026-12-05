"""Phase boundaries and triple points of the A5 general mean field, from the grid scan."""
import sys, os, pickle, numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq, fsolve
os.environ.setdefault("ADJ", "0")
from scan import gm, label, ADJ, DF
NAMES = {60: "D", 12: "A4", 6: "S3", 3: "Z3", 4: "V4", 5: "Z5", 10: "D5", 2: "Z2"}
def lab(x, dF=0.0):
    t = label(x)[0]
    return NAMES.get(t, f"n{t}") if t != 1 else ("O" if dF < 1e-7 else "mix")
def loc(x, b, ga):
    F, y = gm.minimize(x, b, ga); return F, y, label(y)[0]
def follow(x, top, P0, P1, n=24):
    """Branch of the same `top` label from P0 toward P1, warm-started."""
    out = []
    for s in np.linspace(0, 1, n + 1):
        b, ga = P0 + s * (P1 - P0); F, y, t = loc(x, b, ga)
        if t != top: break
        out.append((s, F, y)); x = y
    return out
def edge(args):
    P0, P1, x0, x1 = args
    t0, t1 = label(x0)[0], label(x1)[0]
    A = follow(x0, t0, P0, P1); B = follow(x1, t1, P1, P0)
    B = [(1 - s, F, y) for s, F, y in B][::-1]
    sa, sb = {round(s, 6): (F, y) for s, F, y in A}, {round(s, 6): (F, y) for s, F, y in B}
    common = sorted(set(sa) & set(sb))
    if len(common) < 2:   # no coexistence interval: continuous (or branch lost)
        s = A[-1][0] if A else 0.0
        return dict(P=(P0 + s * (P1 - P0)).tolist(), labs=(t0, t1), kind="continuous?", spin=(A[-1][0] if A else 0, B[0][0] if B else 1))
    d = [sa[s][0] - sb[s][0] for s in common]
    for i in range(len(common) - 1):
        if d[i] < 0 <= d[i + 1]:
            c0, c1 = common[i], common[i + 1]
            def f(s):
                b, ga = P0 + s * (P1 - P0)
                return loc(sa[c0][1], b, ga)[0] - loc(sb[c1][1], b, ga)[0]
            s = brentq(f, c0, c1, xtol=1e-6)
            return dict(P=(P0 + s * (P1 - P0)).tolist(), labs=(t0, t1), kind="first")
    return dict(P=None, labs=(t0, t1), kind="no-crossing", d=d)
if __name__ == "__main__":
    S = pickle.load(open(f"results/scan_{ADJ}.pkl", "rb")); bs, gs = S["bs"], S["gs"]
    nb, ng = len(bs), len(gs)
    X = np.array([o[4] for o in S["out"]]).reshape(nb, ng, -1)
    dF = np.array([o[2] - o[3] for o in S["out"]]).reshape(nb, ng)
    T = np.array([[label(X[i, j])[0] for j in range(ng)] for i in range(nb)])
    jobs, where = [], []
    for i in range(nb):
        for j in range(ng):
            for di, dj in ((0, 1), (1, 0)):
                k, l = i + di, j + dj
                if k < nb and l < ng and T[i, j] != T[k, l]:
                    jobs.append((np.array([bs[i], gs[j]]), np.array([bs[k], gs[l]]), X[i, j], X[k, l])); where.append((i, j, k, l))
    with Pool(19) as P:
        E = P.map(edge, jobs, chunksize=2)
    pickle.dump(dict(T=T, dF=dF, edges=list(zip(where, E))), open(f"results/edges_{ADJ}.pkl, "wb"))
    from collections import Counter
    print(Counter((tuple(sorted(e["labs"])), e["kind"]) for e in E))
