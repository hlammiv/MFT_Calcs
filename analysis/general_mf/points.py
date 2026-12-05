"""Test the class-function ansatz at specific (beta, gamma) points against the general mean field.
Usage: python points.py points.json   (entries: [name, label, beta, gamma] or [..., adj]).
Uses general_mf.verify, which seeds relaxed starts on every subgroup class; random sources alone
miss subgroup phases (e.g. A4 in A5)."""
import sys, json
from multiprocessing import Pool
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "core"))
from general_mf import verify
def test(x):
    name, label, b, ga = x[:4]; adj = x[4] if len(x) > 4 else 0
    d, top, _ = verify(name, adj, b, ga)
    return name, label, b, ga, d, top
if __name__ == "__main__":
    with Pool(19) as p:
        for r in p.imap(test, json.load(open(sys.argv[1]))):
            print(f"{r[0]:6s} {r[1]:22s} beta={r[2]:8.4f} gamma={r[3]:8.4f}  dF={r[4]:.2e} top={r[5]}", flush=True)
