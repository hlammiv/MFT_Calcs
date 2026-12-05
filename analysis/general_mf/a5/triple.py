import os, sys, pickle, json, numpy as np
from scipy.optimize import brentq, fsolve
from scan import gm, label, ADJ, closure
S = pickle.load(open(f"results/scan_{ADJ}.pkl", "rb")); bs, gs = S["bs"], S["gs"]
X = np.array([o[4] for o in S["out"]]).reshape(len(bs), len(gs), -1)
T = np.array([[label(X[i, j])[0] for j in range(len(gs))] for i in range(len(bs))])
def seed(t, b, ga):  # nearest grid solution with label t
    i, j = np.argwhere(T == t).T; k = np.argmin((bs[i] - b)**2 + (gs[j] - ga)**2); return X[i[k], j[k]]
def F(t, b, ga, x=None):
    Fv, y = gm.minimize(seed(t, b, ga) if x is None else x, b, ga); assert label(y)[0] == t, (t, b, ga, label(y)[0]); return Fv
# which elements carry the top weight in each phase; are they subgroups?
for t in sorted(set(T.ravel())):
    i, j = np.argwhere(T == t)[len(np.argwhere(T == t)) // 2]; x = X[i, j]; p = np.exp(x - x.max())
    top = np.flatnonzero(p >= p.max() * (1 - 1e-3)); print("label", t, "top set closes to order", len(closure(list(top))), "at", bs[i].round(2), gs[j].round(2), "svM", np.round(label(x)[1], 3), "svA", np.round(label(x)[2], 3))
out = {}
bA = brentq(lambda b: F(12, b, -8) - F(60, b, -8), 4.0, 4.6, xtol=1e-10)
print("D-A4 line beta =", bA, " gamma-independence:", [round(brentq(lambda b: F(12, b, g) - F(60, b, g), 4.0, 4.6, xtol=1e-10) - bA, 12) for g in (-2, -13)])
g1 = brentq(lambda g: F(1, bA, g) - F(60, bA, g), -1.7, -1.4, xtol=1e-10); out["D/A4/O"] = (bA, g1); print("D/A4/O triple point (beta, gamma) =", bA, g1)
if (T == 3).any():
    sol = fsolve(lambda v: [F(1, *v) - F(12, *v), F(3, *v) - F(12, *v)], [6.2, -3.1], xtol=1e-12)
    out["A4/Z3/O"] = tuple(sol); print("A4/Z3/O triple point (beta, gamma) =", sol, "residual", F(1, *sol) - F(12, *sol), F(3, *sol) - F(12, *sol))
json.dump(out, open(f"results/triple_{ADJ}.json", "w"))
