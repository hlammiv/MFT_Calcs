"""Test the class-function ansatz at specific (beta, gamma) points against the general mean field."""
import sys, os, json, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, str(__import__("pathlib").Path(HERE).parents[1] / "core"))
import general_mf as load4; match23 = load4.match; from general_mf import GenMF; from mft_fast import Group
_C = {}
SU4 = {"A5", "C4_A5", "SL2_9_d_C2", "2_A7", "G6", "C4_6_S5", "A5_d_C8", "SL2_9_d_C2_d_C2"}
def _get(name, adj):
    if (name, adj) not in _C:
        _C[(name, adj)] = load4.match(name, adj) if name in SU4 else match23(name)
    return _C[(name, adj)]
def test(args):
    name, label, b, ga, ns = args[:5]; adj = args[5] if len(args) > 6 else 0
    r = _get(name, adj); gm = GenMF(r["DF"], r["DA"]); g = Group(name, adj_idx=adj)
    fF = np.real(np.trace(r["DF"], axis1=1, axis2=2)) / gm.nF; fA = np.real(np.trace(r["DA"], axis1=1, axis2=2)) / gm.nA
    R = g.solve([b], [ga]); Fr = R["F"][0, 0]; rng = np.random.default_rng(abs(hash((name, label))) % 2**32)
    best = Fr
    th0 = R["h"][0, 0] * fF + R["k"][0, 0] * fA
    for th in [th0 + rng.normal(0, 0.5, gm.n) for _ in range(5)] + gm.starts(rng, ns, 6 * max(b, abs(ga)) + 2):
        best = min(best, gm.minimize(th, b, ga)[0])
    return name, label, b, ga, Fr - best
if __name__ == "__main__":
    pts = json.load(open(sys.argv[1]))
    with Pool(19) as p:
        for r in p.imap(test, [tuple(x[:4]) + (int(sys.argv[2]),) + tuple(x[4:]) + (None,) for x in pts]):
            print(f"{r[0]:6s} {r[1]:22s} beta={r[2]:8.4f} gamma={r[3]:8.4f}  dF={r[4]:.2e}", flush=True)
