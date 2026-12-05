import sys, json, glob
from multiprocessing import Pool
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "core"))
from general_mf import verify
S = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
pts = []
for f in sorted(glob.glob(f"{S}/points/pts_*.json")): pts += [tuple(x) + ((0,) if len(x) == 4 else ()) for x in json.load(open(f))]
pts = sorted(set(p for p in pts if p[0] != "C4_A5"), key=lambda p: -{"G6": 9, "2_A7": 5, "SL2_9_d_C2_d_C2": 4}.get(p[0], 1))
def run(p):
    name, lab, b, ga, adj = p
    d, top, ns = verify(name, adj, b, ga)
    return name, adj, lab, b, ga, d, top, ns
if __name__ == "__main__":
    res = []
    with Pool(19) as P:
        for r in P.imap_unordered(run, pts):
            res.append(r); print(f"{r[0]:16s} adj{r[1]} {r[2]:22s} b={r[3]:8.3f} g={r[4]:8.3f} dF={r[5]:9.2e} top={r[6]} starts={r[7]}" + ("  <-- PREEMPTED" if r[5] > 1e-6 else ""), flush=True)
    json.dump(res, open(f"{S}/results/verify_all.json", "w"))
