"""Class-ansatz D-O line and the kink / C ridge on the ordered branch, for overlay."""
import sys, os, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "core"))
from mft_fast import Group
from phase_structure import ridge_minus_line
ADJ = int(os.environ.get("ADJ", 0))
def one(b):
    g = Group("A5", adj_idx=ADJ); out = {"beta": float(b)}
    for key in ("kink", "C"):
        d, info = ridge_minus_line(g, b, key, (-14, 4), 3.0)
        out[key] = info.get("ridge"); out["line"] = info.get("line")
    return out
if __name__ == "__main__":
    with Pool(19) as P: R = P.map(one, np.linspace(3.0, 14, 45))
    json.dump(R, open(f"results/ridge_{ADJ}.json", "w"), indent=0)
