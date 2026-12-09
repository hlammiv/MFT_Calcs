"""Print candidate transitions per (N, L, gamma): specific-heat peaks and the largest plaquette jumps on
each leg of each chain, plus Y and Phin just before and after. Used to build results/transitions.csv
by hand (the curated table also uses the cycle figures).

    python peaks.py [N] [L]
"""
import sys
from collections import defaultdict
import numpy as np
from analyze import all_runs


def legpeaks(b, C, P1, P2, k=3):
    o = np.argsort(b); b, C, P1, P2 = b[o], C[o], P1[o], P2[o]
    med = np.median(C)
    pk = [i for i in range(1, len(b) - 1) if C[i] >= C[i - 1] and C[i] >= C[i + 1] and C[i] > 4 * med + 0.05]
    pk = sorted(pk, key=lambda i: -C[i])[:k]
    jump = np.abs(np.diff(P1)) + np.abs(np.diff(P2))
    jj = [i for i in np.argsort(-jump)[:k] if jump[i] > 0.08]
    return sorted(round(b[i], 2) for i in pk), sorted((round(b[i], 2), round(b[i + 1], 2), round(jump[i], 2)) for i in jj)


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else None
    L = int(sys.argv[2]) if len(sys.argv) > 2 else None
    G = defaultdict(list)
    for r in all_runs():
        if (N and r["N"] != N) or (L and r["L"] != L):
            continue
        G[(r["N"], r["L"], r["gamma"])].append(r)
    for key in sorted(G):
        print(key)
        for r in G[key]:
            for lg in (0, 1):
                m = r["leg"] == lg
                pk, jj = legpeaks(r["beta"][m], r["C"][m], r["P1"][m], r["P2"][m])
                print(f"   {r['start']:4s} leg{lg} b[{r['beta'][m].min():.2f},{r['beta'][m].max():.2f}]  C-peaks {pk}  jumps {jj}")
