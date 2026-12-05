import sys, numpy as np; sys.path.insert(0, sys.path[0]); sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "core"))
from subphase import load, FH; from mft_fast import Group
for spec in sys.argv[1:]:
    name, adj, bmax, glo = spec.split(":"); adj = int(adj); bmax = float(bmax); glo = float(glo)
    Hs, nF, nA, order = load(name, adj); g = Group(name, adj_idx=adj)
    bs, gs = np.linspace(0.05, bmax, 160), np.linspace(glo, 6, 161); R = g.solve(bs, gs)
    B, Gm = np.meshgrid(bs, gs, indexing="ij"); wins = []
    for h, kF, kA in sorted(set(Hs)):
        if h in (1, order): continue
        d = FH(h, kF, kA, nF, nA, B, Gm) - R["F"]
        if (d < -1e-9).any():
            m = d < -1e-9
            wins.append(dict(H=h, kF=kF, kA=kA, beta_min=round(B[m].min(), 2), gamma=(round(Gm[m].min(), 2), round(Gm[m].max(), 2)), gain=round(-d.min(), 3)))
    print(f"{name} adj{adj} |G|={order} nsub={len(Hs)}:", wins if wins else "none", flush=True)
