import os, sys, json, pickle, numpy as np
from multiprocessing import Pool
import ridge
ADJ = ridge.ADJ
E = pickle.load(open(f"results/edges_{ADJ}.pkl, "rb"))["edges"]
P = np.array(sorted([e["P"] for w, e in E if e["P"] is not None and 1 in e["labs"] and 60 not in e["labs"]]))
bnd = lambda b: np.interp(b, P[:, 0], P[:, 1])
if __name__ == "__main__":
    bs = np.linspace(4.4, 13.4, 46)
    with Pool(19) as p: R = p.map(ridge.one, bs)
    json.dump(R, open(f"results/ridge_fine_{ADJ}.json", "w"))
    for r in R:
        b = r["beta"]; f = lambda v: None if v is None else round(v - bnd(b), 3)
        print(f"beta {b:6.2f} O-boundary {bnd(b):7.3f}  kink-bnd {f(r['kink'])}  C-bnd {f(r['C'])}")
