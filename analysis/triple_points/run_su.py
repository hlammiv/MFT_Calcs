"""Ridge-meets-line triple points for the SU(N) subgroups (both definitions).
Usage: python run_su.py OUT.json   (about 15 min on 13 cores)"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
from mft_fast import Group
from phase_structure import ridge_triple_point
# (group, adjoint index, beta_max, gamma_min)
JOBS = [("BT",0,10,-12),("BO",0,10,-12),("BI",0,12,-14),("S108",0,16,-20),("S216",0,16,-20),("S648",0,16,-20),
        ("S1080",0,16,-20),("A5",0,16,-20),("A5",1,16,-20),("A5",2,14,-16),("C4_A5",0,16,-20),("C4_A5",1,16,-20),
        ("C4_A5",2,16,-20),("C4_A5",3,14,-16),("SL2_9_d_C2",0,26,-30),("SL2_9_d_C2",1,18,-16),("2_A7",0,22,-22),
        ("G6",0,24,-22),("C4_6_S5",0,14,-12),("C4_6_S5",1,20,-22),("C4_6_S5",2,18,-18),("A5_d_C8",0,18,-16),
        ("A5_d_C8",1,20,-20),("A5_d_C8",2,24,-28),("SL2_9_d_C2_d_C2",0,22,-24),("SL2_9_d_C2_d_C2",1,18,-14)]
def run(job):
    name, adj, bmax, glo = job
    g = Group(name, adj_idx=adj)
    r = {k: ridge_triple_point(g, k, (1.5, bmax), (glo, 6), 0.3 * abs(glo) + 2) for k in ("kink", "C")}
    return f"{name}_{adj}", {"adjoint": str(g.adjoint_label), **{k: {"beta": v["beta"], "gamma": v["gamma"]} for k, v in r.items()}}
if __name__ == "__main__":
    with Pool(13) as p:
        json.dump(dict(p.map(run, JOBS)), open(sys.argv[1], "w"), indent=1)
