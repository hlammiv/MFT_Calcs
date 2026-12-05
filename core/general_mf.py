"""General (matrix-valued) mean field for a finite gauge group.

General (matrix) mean field: minimize over the full single-link distribution p(g) = softmax(theta).
F[p] = d sum p ln p - (d/2)(d-1) [beta/nF Re tr(M M M^+ M^+) + gamma/nA Re tr(A A A^+ A^+)],
M = sum p D_F(g), A = sum p D_A(g). The class-function ansatz of mft_fast is the special case
p ~ exp(h Re chi_F/nF + k chi_A/nA).

The trial state is any single-link distribution p(g) on the group, so this contains every phase the
class-function ansatz of mft_fast misses (subgroup phases, mixtures of a few non-central elements).
Used to check that quoted mean-field results are global minima (analysis/general_mf).
"""
import json, itertools
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp



class GenMF:
    def __init__(self, DF, DA, d=4):
        self.DF, self.DA, self.d = DF, DA, d
        self.nF, self.nA = DF.shape[1], DA.shape[1]
        self.q = 0.5 * d * (d - 1)
        self.n = len(DF)
    @staticmethod
    def _P(M):
        Md = M.conj().T
        return np.real(np.trace(M @ M @ Md @ Md)), M @ Md @ Md + Md @ Md @ M
    def fg(self, th, b, ga):
        lp = th - logsumexp(th); p = np.exp(lp)
        M = np.einsum("g,gij->ij", p, self.DF); A = np.einsum("g,gij->ij", p, self.DA)
        PF, XF = self._P(M); PA, XA = self._P(A)
        F = self.d * (p @ lp) - self.q * (b * PF / self.nF + ga * PA / self.nA)
        gp = self.d * (lp + 1) - self.q * (b / self.nF * 2 * np.real(np.einsum("gij,ji->g", self.DF, XF))
                                          + ga / self.nA * 2 * np.real(np.einsum("gij,ji->g", self.DA, XA)))
        return F, p * (gp - p @ gp)
    def minimize(self, th0, b, ga):
        r = minimize(self.fg, th0, args=(b, ga), jac=True, method="L-BFGS-B", options=dict(maxiter=3000, gtol=1e-10, ftol=1e-15))
        return r.fun, r.x
    def starts(self, rng, n, scale_max):
        """Random sources: p ~ exp(Re tr(H^+ D_F) + Re tr(K^+ D_A)) with random complex H, K, plus
        two-element mixtures (the configuration the class ansatz misses for Z_N)."""
        out = []
        for i in range(n):
            if i % 3 == 2:
                th = np.zeros(self.n); j = rng.integers(self.n, size=2); th[j] = rng.uniform(2, scale_max); out.append(th + rng.normal(0, .1, self.n)); continue
            s = rng.uniform(0.1, 1) * scale_max
            H = (rng.normal(size=(self.nF, self.nF)) + 1j * rng.normal(size=(self.nF, self.nF))) * s / self.nF
            K = (rng.normal(size=(self.nA, self.nA)) + 1j * rng.normal(size=(self.nA, self.nA))) * s / self.nA * rng.uniform(0, 1)
            out.append(np.real(np.einsum("ij,gij->g", H.conj(), self.DF)) + np.real(np.einsum("ij,gij->g", K.conj(), self.DA)))
        return out


# ---- group matrices from GAP (core/group_files/matrices) -------------------------------
D = json.load(open(Path(__file__).resolve().parent / "group_files" / "groups.json"))
HERE = str(Path(__file__).resolve().parent / "group_files" / "matrices")
def ev(s, w): return np.array(eval(s, {"__builtins__": {}}), float) @ w
def parse(name):
    L = [l for l in open(f"{HERE}/{name}.g4").read().replace("\\\n", "").split("\n") if l]
    N = int(L[0].split()[1]); w = np.exp(2j*np.pi*np.arange(N)/N)
    sizes = np.array(eval(L[1][6:])); ng = int(L[2].split()[1]); irr = []
    i = 3
    while i < len(L):
        d, rest = L[i][4:].split(" ", 1); d = int(d)
        gens = [ev(L[i+1+j][4:], w).reshape(d, d) for j in range(ng)]
        irr.append((d, ev(rest, w), gens)); i += 1 + ng
    return sizes, irr
def close(gF, gA, max_order=10**6):
    """All group elements as (D_F, D_A) pairs, by BFS over words in the generators (D_F is faithful)."""
    key = lambda m: tuple(np.round(m, 6).ravel().view(float))
    F = [np.eye(len(gF[0]), dtype=complex)]; A = [np.eye(len(gA[0]), dtype=complex)]; seen = {key(F[0])}; frontier = [0]
    while frontier:
        new = []
        for i in frontier:
            for a, b in zip(gF, gA):
                m = F[i] @ a; k = key(m)
                if k not in seen:
                    seen.add(k); F.append(m); A.append(A[i] @ b); new.append(len(F) - 1)
        frontier = new
        if len(F) > max_order: raise RuntimeError("too many elements")
    return np.array(F), np.array(A)
def unitarize(M):
    P = np.einsum("gji,gjk->ik", M.conj(), M) / len(M); ev_, V = np.linalg.eigh(P)
    R = V @ np.diag(np.sqrt(ev_)) @ V.conj().T
    return np.einsum("ij,gjk,kl->gil", R, M, np.linalg.inv(R))
def match(key_name, adj_idx=0, file=None):
    """Unitary matrices D_F(g), D_A(g) for every element, for the irreps whose characters match groups.json."""
    file = file or key_name
    sizes, irr = parse(file)
    G = D[key_name]; F = np.real(np.array(G["FUNDAMENTAL_REP"], complex)); A = G["ADJOINT_REP"]
    A = np.real(np.array(A[adj_idx] if isinstance(A[0], list) else A, complex)); S = np.array(G["SIZE"])
    tgt = Counter(zip(np.round(F, 6), np.round(A, 6), S))
    for (dF, cF, gF), (dA, cA, gA) in itertools.product(irr, repeat=2):
        if dF == round(F[0]) and dA == round(A[0]) and Counter(zip(np.round(cF.real, 6), np.round(cA.real, 6), sizes)) == tgt:
            MF, MA = close(gF, gA, max_order=int(S.sum()) + 1)
            if len(MF) != S.sum():      # Re chi cannot tell a faithful irrep from a non-faithful twin
                continue
            return dict(DF=unitarize(MF), DA=unitarize(MA), gF=gF, raw=MF)
    raise ValueError("no match")


# ---- subgroup-seeded starts -------------------------------------------------------------
def subgroups(r, name):
    """Element indices of one representative of every conjugacy class of subgroups, from
    <name>.words (GAP: generators of each representative as words in the group generators).
    Each closure is checked against the order GAP reports."""
    key = lambda m: tuple(np.round(m, 6).ravel().view(float))
    idx = {key(m): i for i, m in enumerate(r["raw"])}
    gF = r["gF"]; inv = [np.linalg.inv(g) for g in gF]
    out = []
    for l in open(f"{HERE}/{name}.words").read().replace("\\\n", "").split("\n")[1:]:
        if not l.startswith("H "):
            continue
        size, words = l[2:].split(" ", 1); size = int(size)
        gens = []
        for w in eval(words, {"__builtins__": {}}):
            m = np.eye(len(gF[0]), dtype=complex)
            for a in w:
                m = m @ (gF[a - 1] if a > 0 else inv[-a - 1])
            gens.append(m)
        H = close(gens, gens, max_order=size + 1)[0] if gens else np.eye(len(gF[0]), dtype=complex)[None]
        el = sorted({idx[key(m)] for m in H})
        if len(el) != size:
            raise RuntimeError(f"{name}: subgroup closure {len(el)} != {size}")
        out.append(np.array(el))
    return out


def verify(name, adj, beta, gamma, n_random=12, cut=6.0, seed=0):
    """Global check of the class ansatz at (beta, gamma): relaxed starts from the class solution,
    from every subgroup class H whose frozen free energy is within `cut` of the class one (uniform
    on H at three strengths), and random sources. Returns (F_class - F_best, |top set| of best)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mft_fast import Group
    r = match(name, adj); gm = GenMF(r["DF"], r["DA"]); g = Group(name, adj_idx=adj)
    R = g.solve([beta], [gamma]); Fc = R["F"][0, 0]
    fF = np.real(np.trace(r["DF"], axis1=1, axis2=2)) / gm.nF; fA = np.real(np.trace(r["DA"], axis1=1, axis2=2)) / gm.nA
    rng = np.random.default_rng(seed)
    S = [R["h"][0, 0] * fF + R["k"][0, 0] * fA]
    for H in subgroups(r, name):
        if 1 < len(H) < gm.n:
            kF = np.real(np.trace(r["DF"][H].sum(0))) / len(H); kA = np.real(np.trace(r["DA"][H].sum(0))) / len(H)
            FH = -gm.d * np.log(len(H)) - gm.q * (beta * kF / gm.nF + gamma * kA / gm.nA)
            if FH - Fc < cut:
                S += [s * np.isin(np.arange(gm.n), H) for s in (3.0, 8.0, 15.0)]
    S += gm.starts(rng, n_random, 6 * max(beta, abs(gamma)) + 2)
    best = (Fc, None)
    for th in S:
        F, x = gm.minimize(th + rng.normal(0, 0.05, gm.n), beta, gamma)
        if F < best[0]:
            best = (F, x)
    top = 0 if best[1] is None else int((best[1] >= best[1].max() + np.log(1 - 1e-3)).sum())
    return Fc - best[0], top, len(S)
