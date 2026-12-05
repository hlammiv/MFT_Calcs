import sys, json, itertools, numpy as np
from collections import Counter
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "core")); from mft_fast import Group
D = json.load(open(__import__("pathlib").Path(__file__).resolve().parents[2] / "core/group_files/groups.json"))
HERE = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "core/group_files/matrices")
def load(name, adj=0):
    L = [l for l in open(f"{HERE}/{name}.sub").read().replace("\\\n", "").split("\n") if l]
    N = int(L[0].split()[1]); w = np.exp(2j*np.pi*np.arange(N)/N); sizes = np.array(eval(L[1][6:]))
    chis = [(int(l.split()[1]), np.array(eval(l.split(" ", 2)[2]), float) @ w) for l in L if l.startswith("chi ")]
    Hs = [(int(l.split()[1]), eval(l.split(" ", 2)[2])) for l in L if l.startswith("H ")]
    G = D[name]; F = np.real(np.array(G["FUNDAMENTAL_REP"], complex)); A = G["ADJOINT_REP"]
    A = np.real(np.array(A[adj] if isinstance(A[0], list) else A, complex)); S = np.array(G["SIZE"])
    tgt = Counter(zip(np.round(F, 6), np.round(A, 6), S))
    for i, j in itertools.product(range(len(chis)), repeat=2):
        if chis[i][0] == round(F[0]) and chis[j][0] == round(A[0]) and \
           Counter(zip(np.round(chis[i][1].real, 6), np.round(chis[j][1].real, 6), sizes)) == tgt:
            return [(h, k[i], k[j]) for h, k in Hs], int(round(F[0])), int(round(A[0])), int(S.sum())
    raise ValueError(name)
def FH(h, kF, kA, nF, nA, b, ga, d=4): return -d*np.log(h) - 0.5*d*(d-1)*(b*kF/nF + ga*kA/nA)
if __name__ == "__main__":
    RANGES = {"BT": (10, -12, 4), "BO": (10, -12, 4), "BI": (12, -14, 4), "S108": (16, -20, 6), "S216": (16, -20, 6), "S648": (16, -20, 6), "S1080": (16, -20, 6)}
    for name, (bmax, glo, ghi) in RANGES.items():
        Hs, nF, nA, order = load(name); g = Group(name)
        bs, gs = np.linspace(0.05, bmax, 160), np.linspace(glo, ghi, 161); R = g.solve(bs, gs)
        B, Gm = np.meshgrid(bs, gs, indexing="ij"); wins = []
        for h, kF, kA in sorted(set(Hs)):
            if h in (1, order): continue
            d = FH(h, kF, kA, nF, nA, B, Gm) - R["F"]
            if (d < -1e-9).any():
                m = d < -1e-9
                wins.append(dict(H=h, kF=kF, kA=kA, beta_min=round(B[m].min(), 2), gamma_range=(round(Gm[m].min(), 2), round(Gm[m].max(), 2)), max_gain=round(-d.min(), 3)))
        print(name, f"|G|={order}", "subgroup states beating the class ansatz:", wins if wins else "none")
