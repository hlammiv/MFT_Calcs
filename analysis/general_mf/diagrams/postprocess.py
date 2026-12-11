"""Clean phase diagrams from the outputs of diagram.py (no new minimization of the scan).

    python postprocess.py [NAME_adjADJ ...]      # default: every scan found in results/ and remote/results/

For each diagram:
  * every phase gets a name: disordered, ordered (class ansatz), non-class ordered, links on a
    subgroup H (identified by order, element orders and commutativity; "centre" if central), or a
    two-element state {1, g};
  * boundaries are drawn as lines through the edge points of diagram.py (solid: first order,
    dashed: continuous);
  * triple points are de-duplicated (same three phases within one grid cell);
  * figures/clean/NAME_adjADJ.{png,pdf} and results/summary.json, results/summary.md are written.
"""
import json, pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "core"))
import diagram as dg  # noqa: E402

TIER = 0.05
ISLAND = 4   # regions smaller than this many grid points are treated as unresolved
NONCLASS = "non-class (not a class function)"
# legend text: for Z_N every distribution is a class function, so NC means "outside the class ansatz"
DISPLAY = {NONCLASS: "non-class (NC): outside the class ansatz"}
TEX = {"BT": r"$\mathbb{BT}$", "BO": r"$\mathbb{BO}$", "BI": r"$\mathbb{BI}$",
       "S108": r"$\Sigma(36\times3)$", "S216": r"$\Sigma(72\times3)$", "S648": r"$\Sigma(216\times3)$",
       "S1080": r"$\Sigma(360\times3)$", "A5": r"$A_5$", "A5_d_C8": r"$A_5\rtimes C_8$",
       "C4_6_S5": r"$C_{4\cdot6}S_5$", "SL2_9_d_C2": r"$SL(2,9)\rtimes C_2$",
       "SL2_9_d_C2_d_C2": r"$SL(2,9)\rtimes(C_2\times C_2)$", "2_A7": r"$2\cdot A_7$", "G6": r"$Sp(4,3)$"}
SMALL = {  # (order, number of involutions, has element of order 4, abelian) -> name
    (4, 3, False, True): "Z2xZ2", (6, 3, False, False): "S3", (8, 5, True, False): "D4",
    (8, 1, True, False): "Q8", (8, 3, True, True): "Z4xZ2", (8, 7, False, True): "Z2^3",
    (9, 0, False, True): "Z3xZ3", (10, 5, False, False): "D5", (12, 3, False, False): "A4",
    (12, 7, False, False): "D6", (12, 1, True, False): "Dic3", (12, 3, False, True): "Z6xZ2",
    (24, 1, True, False): "SL(2,3)", (24, 9, True, False): "S4", (20, 5, True, False): "F5",
    (16, 1, True, False): "Q16", (27, 0, False, False): "3^(1+2)", (27, 0, False, True): "Z3^3",
}


def elem_order(m, cap=400):
    p, I = m.copy(), np.eye(len(m))
    for k in range(1, cap + 1):
        if np.allclose(p, I, atol=1e-8):
            return k
        p = p @ m
    return cap


def name_subgroup(mats, centre=True):
    n = len(mats)
    orders = [elem_order(m) for m in mats]
    central = all(np.allclose(m, m[0, 0] * np.eye(len(m)), atol=1e-8) for m in mats)
    abelian = all(np.allclose(a @ b, b @ a, atol=1e-8) for a in mats for b in mats) if n <= 64 else False
    if max(orders) == n:
        nm = f"Z{n}"
    else:
        nm = SMALL.get((n, orders.count(2), 4 in orders, abelian), f"order {n}")
    return nm + (" (centre)" if centre and central and n > 1 else "")


FIXED = {"disordered": "#e6e6e6", "ordered": "#cfe0f3", None: "#f6dcb8"}
SUBCOL = {"Z2": "#f7eeb0", "Z3": "#d4ecd0", "Z4": "#f7eeb0", "Z6": "#cfeceb", "S3": "#cfeceb", "Q8": "#ead3ea",
          "A4": "#f2cfcf", "Z3^3": "#dcdcf5"}


def merge_name(nm):
    return NONCLASS if nm.startswith(("pair", "non-class")) or " elements, generating" in nm else nm


def phase_colour(name):
    """One colour per kind of phase, the same in every figure."""
    if name in FIXED:
        return FIXED[name]
    if name.startswith("non-class"):
        return FIXED[None]
    if "(centre)" in name:
        return "#f7eeb0"
    h = name.replace("links on ", "").split()[0]
    return SUBCOL.get(h, "#e9e1d3")



def boundary_polylines(P, cell, triples=(), pair=None, link=3.0):
    """Order scattered boundary points into polylines: connect points within `link` fine cells, and in
    each connected piece follow the longest path of its minimum spanning tree. Ends within two fine
    cells... of a triple point of the same two phases are extended to it."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, shortest_path
    Z = P / np.asarray(cell, float)
    pr = cKDTree(Z).query_pairs(link, output_type="ndarray")
    out = []
    if not len(pr):
        return out
    w = np.hypot(*(Z[pr[:, 0]] - Z[pr[:, 1]]).T) + 1e-9
    G = coo_matrix((w, (pr[:, 0], pr[:, 1])), shape=(len(Z), len(Z))).tocsr()
    nc, comp = connected_components(G, directed=False)
    T = minimum_spanning_tree(G)
    T = T + T.T
    tp = np.array([(t["beta"], t["gamma"]) for t in triples if pair is None or set(pair) <= set(t["keys"])], float).reshape(-1, 2)
    for c in range(nc):
        idx = np.flatnonzero(comp == c)
        if len(idx) < 3:
            continue
        sub = T[idx][:, idx]
        d0 = shortest_path(sub, directed=False, indices=0)
        a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
        da, pred = shortest_path(sub, directed=False, indices=a, return_predecessors=True)
        b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
        path = [b]
        while path[-1] != a:
            path.append(pred[path[-1]])
        Q = P[idx[path]]
        if len(Q) >= 5:   # light smoothing of bisection noise; the ends are kept fixed
            Qs = Q.copy()
            Qs[1:-1] = (Q[:-2] + 2 * Q[1:-1] + Q[2:]) / 4
            Q = Qs
        for end in (0, -1):
            if len(tp):
                dd = np.hypot(*((tp - Q[end]) / cell).T)
                if dd.min() < 2.5 * link:
                    q = tp[dd.argmin()][None]
                    Q = np.vstack([q, Q]) if end == 0 else np.vstack([Q, q])
        out.append(Q)
    return out

HERE_PP = Path(__file__).resolve().parent

class Diagram:
    def __init__(self, base):
        self.base = base
        self.name, adj = base.rsplit("_adj", 1); self.adj = int(adj)
        d = HERE / "results" if (HERE / "results" / f"{base}_scan.pkl").exists() else HERE / "remote" / "results"
        self.D = pickle.load(open(d / f"{base}_scan.pkl", "rb"))
        self.E = pickle.load(open(d / f"{base}_edges.pkl", "rb"))
        # solved triple points (diagram.py --stage triple); without them, triple points come from the grid
        tj = d / f"{base}_triple.json"
        self.T = json.load(open(tj)) if tj.exists() else []
        tr = HERE / "results" / f"{base}_trace.pkl"
        self.trace = pickle.load(open(tr, "rb")) if tr.exists() else None
        if self.trace:
            self.D["rows"] = self.trace["rows"]
        dg._init(self.name, self.adj); self.S = dg.S
        for r in self.D["rows"]:
            for p in r:
                p["lab"] = self.S.label(p["x"])
        self.bs, self.gs = self.D["bs"], self.D["gs"]
        self.K = np.array([[str(dg.phase_key(p)) for p in r] for r in self.D["rows"]], dtype=object)
        self._cache = {}
        self.detail = np.array([[self.point_name(p) for p in r] for r in self.D["rows"]], dtype=object)
        self.N = np.vectorize(merge_name, otypes=[object])(self.detail)
        self.merged = self.merge_stripes()
        self.names = sorted(set(self.N.ravel()))
        from scipy import ndimage
        self.comp = np.zeros(self.N.shape, int)   # size of the connected region each grid point is in
        for nm in self.names:
            lab, _ = ndimage.label(self.N == nm)
            sizes = np.bincount(lab.ravel())
            self.comp[lab > 0] = sizes[lab[lab > 0]]

    # ---- stripes ------------------------------------------------------------------------
    def merge_stripes(self):
        """A non-class family whose weights pass through a subgroup-symmetric point (e.g. three heavy
        weights crossing (a,a,b) -> (a,b,b)) is labelled "links on H" along a thin line inside the non-class
        region. Such a stripe is not a phase: merge a subgroup region into the non-class phase when it is at
        most one grid point thick between non-class points and the neighbouring non-class state, continued
        to each of its points, is the same minimum (same F within 1e-6, same sorted weights)."""
        from scipy import ndimage
        R = self.D["rows"]; nb, ng = self.N.shape
        merged = np.zeros(self.N.shape, bool)
        def fp(x):
            q = np.exp(x - x.max()); q /= q.sum(); return np.sort(q)[::-1][:8]
        def nc(a, b_):   # non-class, or outside the window (a stripe may run off the edge)
            return not (0 <= a < nb and 0 <= b_ < ng) or self.N[a, b_] == NONCLASS
        changed = True
        while changed:   # point by point, repeated: a stripe is removed from its ends inwards
            changed = False
            for i, j in zip(*np.nonzero(np.vectorize(lambda n: n.startswith("links on"))(self.N))):
                if not (nc(i, j - 1) and nc(i, j + 1)) and not (nc(i - 1, j) and nc(i + 1, j)):
                    continue
                p = R[i][j]
                for a, b_ in [(i, j - 1), (i, j + 1), (i - 1, j), (i + 1, j)]:
                    if 0 <= a < nb and 0 <= b_ < ng and self.N[a, b_] == NONCLASS:
                        F, y = self.S.minimize(R[a][b_]["x"], p["beta"], p["gamma"])
                        if F <= p["F"] + 1e-6 and np.abs(fp(y) - fp(p["x"])).sum() < 0.05:
                            self.N[i, j] = NONCLASS; merged[i, j] = changed = True
                            break
        if merged.any():
            print(f"  {int(merged.sum())} grid points of subgroup stripes merged into the non-class phase")
        return merged

    # ---- names -------------------------------------------------------------------------
    def coset_name(self, idx):
        idx = tuple(int(i) for i in idx)
        if idx not in self._cache:
            g0 = self.S.DF[idx[0]].conj().T
            gens = [g0 @ self.S.DF[i] for i in idx]
            try:
                H = dg.close(gens, gens, max_order=self.S.n)[0]
                self._cache[idx] = name_subgroup(H, centre=not self.name.startswith("Z"))
            except RuntimeError:
                self._cache[idx] = f"order {self.S.n}"
        return self._cache[idx]

    def point_name(self, p):
        """Name of the minimum at one grid point. States are classified by their heavy elements
        (weight >= HEAVY x the largest), so that near-degenerate weights do not split one phase."""
        top, gen = p["lab"]
        if top == self.S.n:
            return "disordered"
        if top == 1 and p["cls"]:
            return "ordered"
        x = p["x"]
        if top == gen and top > 1:
            return "links on " + self.coset_name(np.flatnonzero(x >= x.max() - dg.TOL))
        # a non-class state peaked on a few elements: the largest one plus all elements within TIER
        # (log-weight) of the second largest. Equal and slightly unequal weights get the same name.
        srt = np.sort(x)[::-1]
        T = np.flatnonzero(x >= srt[1] - TIER)
        T = T[np.argsort(-x[T])]
        H = self.coset_name(T)
        if len(T) == 2:
            return f"pair {{1,g}}, <g> = {H}"
        return f"{len(T)} elements, generating {H}"

    def fine_names(self):
        if "fine" in self._cache:
            return self._cache["fine"]
        self._cache["fine"] = self._fine_names()
        return self._cache["fine"]

    def _fine_names(self):
        R = self.trace["refine"]
        nb, ng = len(self.bs), len(self.gs)
        bf = np.linspace(self.bs[0], self.bs[-1], (nb - 1) * R + 1)
        gf = np.linspace(self.gs[0], self.gs[-1], (ng - 1) * R + 1)
        ii = np.clip(np.rint(np.arange(len(bf)) / R).astype(int), 0, nb - 1)
        jj = np.clip(np.rint(np.arange(len(gf)) / R).astype(int), 0, ng - 1)
        NF = self.N[np.ix_(ii, jj)].copy()
        for (i, j), pts in self.trace["cells"].items():
            for n_, p in enumerate(pts):
                a, c = divmod(n_, R + 1)
                nm = merge_name(self.point_name(p))
                # inside a merged stripe, or in a cell whose four corners are all non-class
                corners = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]
                if nm.startswith("links on") and all(self.N[k] == NONCLASS for k in corners) and any(self.merged[k] for k in corners + [(i - 1, j), (i, j - 1), (i + 2, j), (i, j + 2)] if 0 <= k[0] < nb and 0 <= k[1] < ng):
                    nm = NONCLASS
                NF[i * R + a, j * R + c] = nm
        # absorb specks (regions smaller than one coarse cell, R*R fine points) into the most common
        # neighbouring phase: they are below the resolution of the scan
        from scipy import ndimage
        from collections import Counter
        for nm in set(NF.ravel()):
            lab, n = ndimage.label(NF == nm)
            for c in range(1, n + 1):
                m = lab == c
                if m.sum() < R * R:
                    ring = ndimage.binary_dilation(m) & ~m
                    if ring.any():
                        NF[m] = Counter(NF[ring]).most_common(1)[0][0]
        return bf, gf, NF

    # ---- boundaries --------------------------------------------------------------------
    def boundary_points(self):
        if self.trace:
            B = defaultdict(list)
            for e in self.trace["fine"]:
                pair = tuple(sorted((self.N[e["u"]], self.N[e["v"]])))
                if pair[0] != pair[1]:
                    B[pair].append((e["P"], e["kind"]))
            return B
        return self.coarse_boundary_points()

    def coarse_boundary_points(self):
        """Edge points of diagram.py grouped by the (named) phases on either side. The edge list is
        in the order diagram.edges() generated its jobs, which is rebuilt here."""
        jobs = []
        nb, ng = self.K.shape
        for i in range(nb):
            for j in range(ng):
                for di, dj in ((0, 1), (1, 0)):
                    k, l = i + di, j + dj
                    if k < nb and l < ng and self.K[i, j] != self.K[k, l]:
                        jobs.append(((i, j), (k, l)))
        assert len(jobs) == len(self.E), (len(jobs), len(self.E))
        B = defaultdict(list)
        for (u, v), e in zip(jobs, self.E):
            pair = tuple(sorted((self.N[u], self.N[v])))
            if e["P"] is not None and pair[0] != pair[1] and e["kind"] != "none":
                B[pair].append((e["P"], e["kind"]))
        return B

    def triples(self):
        db, dgm = self.bs[1] - self.bs[0], self.gs[1] - self.gs[0]
        out = []
        for t in self.T:
            if not t["converged"]:
                continue
            # diagram.py may move a solution up to two cells from its seed cell: find the nearest cell
            # whose three phases carry the raw labels it reports
            raw = lambda k: k.replace(", 'class')", ")")
            best, keys = np.inf, None
            for i in range(len(self.bs) - 1):
                for j in range(len(self.gs) - 1):
                    ks = sorted({self.K[a, c] for a in (i, i + 1) for c in (j, j + 1)})
                    if len(ks) == 3 and sorted(map(raw, ks)) == sorted(t["phases"]):
                        dist = np.hypot((self.bs[i] + db / 2 - t["beta"]) / db, (self.gs[j] + dgm / 2 - t["gamma"]) / dgm)
                        if dist < best:
                            best = dist
                            keys = sorted({self.N[a, c] for a in (i, i + 1) for c in (j, j + 1)})
            if keys is None or len(keys) < 3:   # two of the three phases are the same phase
                continue
            dup = any(set(keys) == set(u["keys"]) and abs(u["beta"] - t["beta"]) < 1.5 * db
                      and abs(u["gamma"] - t["gamma"]) < 1.5 * abs(dgm) for u in out)
            if not dup:
                out.append(dict(beta=t["beta"], gamma=t["gamma"], keys=keys, phases=keys, exact=True))
        # cells where three merged phases meet but no solved point is nearby: grid-resolution estimate
        for i in range(len(self.bs) - 1):
            for j in range(len(self.gs) - 1):
                ks = sorted({self.N[a, c] for a in (i, i + 1) for c in (j, j + 1)})
                if len(ks) != 3 or min(self.comp[a, c] for a in (i, i + 1) for c in (j, j + 1)) < ISLAND:
                    continue
                b, ga = self.bs[i] + db / 2, self.gs[j] + dgm / 2
                if any(set(ks) == set(u["keys"]) and abs(u["beta"] - b) < 2.5 * db and abs(u["gamma"] - ga) < 2.5 * abs(dgm) for u in out):
                    continue
                out.append(dict(beta=float(b), gamma=float(ga), keys=ks, phases=ks, exact=False))
        if not (self.trace and "cells" in self.trace):
            return out
        bf, gf, NF = self.fine_names()
        R = self.trace["refine"]
        # a triple point has exactly three phase sectors around it. A point inside a thin layer (a
        # sliver of one phase along the boundary of two others) has four or more, and a stale point on
        # a two-phase line has two: such points are dropped. Points within one grid cell of the window edge are
        # kept; a little further in, only the circles that fit are used.
        def sectors(b, ga, r):
            fi = (b - bf[0]) / (bf[1] - bf[0]); fj = (ga - gf[0]) / (gf[1] - gf[0])
            seq = []
            for th in np.linspace(0, 2 * np.pi, 96, endpoint=False):
                i, j = int(round(fi + r * np.cos(th))), int(round(fj + r * np.sin(th)))
                if not (0 <= i < NF.shape[0] and 0 <= j < NF.shape[1]):
                    return None
                seq.append(NF[i, j])
            run = [seq[0]] + [x for k, x in enumerate(seq[1:], 1) if x != seq[k - 1]]
            if len(run) > 1 and run[-1] == run[0]:
                run = run[:-1]
            return len(run)
        def real(b, ga):
            if min(b - self.bs[0], self.bs[-1] - b) < db or min(ga - min(self.gs), max(self.gs) - ga) < abs(dgm):
                return True   # within one grid cell of the window edge: phases there are one cell wide
            n = [x for x in (sectors(b, ga, f * R) for f in (0.5, 0.75, 1.25, 1.75)) if x is not None]
            return not n or 3 in n
        out = [t for t in out if real(t["beta"], t["gamma"])]
        # three phases meeting on the fine grid (each fine cell tested on its own), away from every
        # point found so far: grouped within one coarse cell
        cand = []
        for a in range(NF.shape[0] - 1):
            for c in range(NF.shape[1] - 1):
                ks = sorted(set(NF[a:a + 2, c:c + 2].ravel()))
                if len(ks) == 3:
                    b, ga = bf[a] + (bf[1] - bf[0]) / 2, gf[c] + (gf[1] - gf[0]) / 2
                    if real(b, ga):
                        cand.append((b, ga, ks))
        while cand:
            b, ga, ks = cand[0]
            grp = [q for q in cand if q[2] == ks and abs(q[0] - b) < db and abs(q[1] - ga) < abs(dgm)]
            cand = [q for q in cand if q not in grp]
            b, ga = np.mean([q[0] for q in grp]), np.mean([q[1] for q in grp])
            if not any(set(ks) == set(u["keys"]) and abs(u["beta"] - b) < 2.5 * db and abs(u["gamma"] - ga) < 2.5 * abs(dgm) for u in out):
                out.append(dict(beta=float(b), gamma=float(ga), keys=ks, phases=ks, exact=False))
        return out

    # ---- summary and figure -------------------------------------------------------------
    def summary(self):
        ph = []
        for nm in self.names:
            ii, jj = np.nonzero(self.N == nm)
            sub = {}
            if nm == NONCLASS:
                from collections import Counter
                sub = dict(Counter(self.detail[ii, jj]).most_common(4))
            ph.append(dict(name=nm, points=int(len(ii)), structure=sub,
                           beta=[float(self.bs[ii].min()), float(self.bs[ii].max())],
                           gamma=[float(self.gs[jj].min()), float(self.gs[jj].max())]))
        ph.sort(key=lambda p: -p["points"])
        islands = int((self.comp < ISLAND).sum())
        return dict(diagram=self.base, unresolved_points=islands, group=self.name, adj=self.adj, adjoint_label=str(self.S.g.adjoint_label),
                    window=dict(beta=[float(self.bs[0]), float(self.bs[-1])], gamma=[float(self.gs[0]), float(self.gs[-1])]),
                    phases=ph, triple_points=[{k: v for k, v in t.items() if k != "keys"} for t in self.triples()])

    def class_overlay(self, nb=160, ng=600):
        """First-order lines and the kink ridge of the class ansatz, kept only where the class
        state is the global minimum (all nearby scan points are 'ordered' or 'disordered')."""
        import phase_structure as ps
        g = self.S.g
        bb = np.linspace(self.bs[0], self.bs[-1], nb); gg = np.linspace(min(self.gs), max(self.gs), ng)
        R = g.solve(bb, gg)
        L = g.boundaries(R)
        L = L[L[:, 2] == 1] if len(L) else np.zeros((0, 4))
        ridge = []
        for i, b in enumerate(bb):
            q = ps.ridge_criteria(g, R["h"][i], R["k"][i], b, gg)
            kink, t = q["kink"], q["t"]
            jump = np.r_[False, np.abs(np.diff(R["h"][i])) + np.abs(np.diff(R["k"][i])) > 0.05 * (1 + np.abs(R["h"][i][1:]))]
            near = np.convolve(jump.astype(float), np.ones(9), "same") > 0
            ok = (t > 0.3) & ~near & np.isfinite(kink)
            if ok.sum() < 5:
                continue
            ref = kink[ok].max()
            for j in range(1, ng - 1):
                if ok[j] and kink[j] > kink[j - 1] and kink[j] >= kink[j + 1] and kink[j] > 0.2 * ref and kink[j] > 0:
                    ridge.append((b, gg[j]))
        def is_class(b, ga):
            i = np.abs(self.bs - b).argmin(); j = np.abs(self.gs - ga).argmin()
            nb_ = self.N[max(0, i - 1):i + 2, max(0, j - 1):j + 2]
            return all(n in ("ordered", "disordered") for n in nb_.ravel())
        if self.trace and "cells" in self.trace:
            bf_, gf_, NF_ = self.fine_names()
            def is_class_pt(b, ga):   # the ridge lives inside the ordered phase: test the point itself
                return NF_[np.abs(bf_ - b).argmin(), np.abs(gf_ - ga).argmin()] == "ordered"
        else:
            is_class_pt = is_class
        first = np.array([(b, ga) for b, ga, _, _ in L if is_class(b, ga)])
        ridge = np.array([(b, ga) for b, ga in ridge if is_class_pt(b, ga)]).reshape(-1, 2)
        # keep only ridges that form long connected lines (in frozen regions the criterion is noise)
        if len(ridge):
            from scipy.spatial import cKDTree
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            Z = ridge / [bb[1] - bb[0], gg[1] - gg[0]]
            pr = cKDTree(Z).query_pairs(3.0, output_type="ndarray")
            A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])) if len(pr) else ([], ([], [])), shape=(len(Z), len(Z)))
            _, comp = connected_components(A, directed=False)
            keep = np.zeros(len(Z), bool)
            for c in np.unique(comp):
                m = comp == c
                if np.ptp(ridge[m, 0]) > 0.2 * (bb[-1] - bb[0]) and m.sum() / max(1, len(np.unique(ridge[m, 0]))) < 1.5:
                    keep |= m   # spans a fifth of the window, about one point per beta row
            ridge = ridge[keep]
        return first.reshape(-1, 2), ridge, (bb[1] - bb[0], gg[1] - gg[0])

    def ridge_end(self):
        """(beta, gamma) where the kink ridge meets the first-order line, from analysis/triple_points
        (root-solved on the ordered branch), or None."""
        import json
        d = HERE_PP.parents[1] / "triple_points" / "results"
        g, a = self.base.rsplit("_adj", 1)
        for f, key in ((d / "SU_ridge_triple_points.json", f"{g}_{a}"), (d / "ZN_ridge_triple_points.json", f"{g}_kink")):
            try:
                J = json.load(open(f))
            except OSError:
                continue
            e = J.get(key)
            e = e.get("kink", e) if isinstance(e, dict) else None
            if e and e.get("beta") is not None and e["gamma"] < 0.5:
                return np.array([e["beta"], e["gamma"]])
        return None

    def plot(self, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        hand = self.draw(ax)
        ax.legend(handles=hand, fontsize=6.5, loc="best", framealpha=0.9)
        fig.tight_layout(); fig.savefig(str(path) + ".png", dpi=150); fig.savefig(str(path) + ".pdf"); plt.close(fig)

    def title(self):
        lab = self.S.g.adjoint_label
        sub = f", adjoint ${lab}$" if isinstance(lab, str) and "^" in lab else ""
        return TEX.get(self.name, rf"$\mathbb{{Z}}_{{{self.name[1:]}}}$" if self.name.startswith("Z") else self.name) + sub

    def draw(self, ax, ms=5):
        """Draw the diagram into ax; returns legend handles (phases present, then line and marker styles)."""
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        fine = self.fine_names() if (self.trace and "cells" in self.trace) else None
        allnames = set(self.names) | (set(fine[2].ravel()) if fine else set())
        keys = sorted(allnames, key=lambda k: (k not in FIXED, -(self.N == k).sum()))
        cols = [phase_colour(k) for k in keys]
        idx = {k: i for i, k in enumerate(keys)}
        L = np.vectorize(idx.get)(self.N).astype(float)
        ax.pcolormesh(self.bs, self.gs, L.T, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(keys) - 0.5,
                      shading="nearest", rasterized=True)
        if self.trace and "cells" in self.trace:
            bf, gf, NF = fine
            LF = np.vectorize(idx.get)(NF).astype(float)
            ax.collections[0].remove()
            ax.pcolormesh(bf, gf, LF.T, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(keys) - 0.5,
                          shading="nearest", rasterized=True)
            kinds = defaultdict(list)
            for pair, pts in self.boundary_points().items():
                kinds[pair] += [k for _, k in pts]
            done = set()
            for i_ in range(NF.shape[0]):
                for j_ in range(NF.shape[1]):
                    for k_, l_ in ((i_ + 1, j_), (i_, j_ + 1)):
                        if k_ < NF.shape[0] and l_ < NF.shape[1] and NF[i_, j_] != NF[k_, l_]:
                            done.add(tuple(sorted((NF[i_, j_], NF[k_, l_]))))
            pts_by_pair = self.boundary_points()
            tps = self.triples()
            for A, B in done:
                ks = kinds.get((A, B), [])
                style = "--" if ks and np.mean([k == "first" for k in ks]) < 0.5 else "-"
                P = np.array([p for p, _ in pts_by_pair.get((A, B), [])], float).reshape(-1, 2)
                cell = (bf[1] - bf[0], gf[1] - gf[0])
                drawn = np.zeros((len(bf), len(gf)), bool)
                if len(P) >= 3:
                    # the bisected boundary points are accurate to the bisection tolerance: draw the line
                    # through them, not along the fine grid (whose contours are staircases)
                    for seg in boundary_polylines(P, cell, tps, (A, B)):
                        ax.plot(seg[:, 0], seg[:, 1], color="k", lw=1.0, ls=style)
                        from scipy.spatial import cKDTree
                        Bg, Gg = np.meshgrid(bf, gf, indexing="ij")
                        dist, _ = cKDTree(seg / cell).query(np.c_[Bg.ravel() / cell[0], Gg.ravel() / cell[1]])
                        drawn |= (dist < 2.5).reshape(drawn.shape)
                from scipy.ndimage import gaussian_filter
                inA, inB = (NF == A).astype(float), (NF == B).astype(float)
                sA, sB = gaussian_filter(inA, 1.0), gaussian_filter(inB, 1.0)
                # the A-B boundary where no bisected points cover it: where the smoothed indicators
                # balance, close to both phases
                Z = np.ma.masked_where(((sA + sB) < 0.5) | drawn, sA - sB)
                if Z.mask.all():
                    continue
                ax.contour(bf, gf, Z.T, levels=[0.0], colors="k", linewidths=1.0, linestyles=style)
        else:
            for pair, pts in self.coarse_boundary_points().items():
                for q, k in pts:
                    ax.plot(*q, "k." if k == "first" else "b.", ms=2)
        first, ridge, (cb, cg) = self.class_overlay()
        Z = first / [cb, cg]
        for a in range(len(first)):
            d = np.hypot(*(Z[a + 1:] - Z[a]).T) if a + 1 < len(first) else np.zeros(0)
            for b in np.flatnonzero(d < 2.5) + a + 1:
                ax.plot(first[[a, b], 0], first[[a, b], 1], "-", color="k", lw=1.0)
        # the ridge has about one point per beta row: draw it as polylines in beta (one line, so that
        # the dots show), broken where consecutive points are more than 2.5 cells apart
        if len(ridge):
            P = ridge[np.argsort(ridge[:, 0])]
            end = self.ridge_end()
            if end is not None and np.hypot((P[0, 0] - end[0]) / cb, (P[0, 1] - end[1]) / cg) < 0.25 * len(P):
                P = np.vstack([end[None], P[P[:, 0] > end[0]]])   # extend to where the ridge meets the line
            gap = np.r_[True, np.hypot(*(np.diff(P / [cb, cg], axis=0)).T) > 2.5]
            gap[1] = gap[1] and end is None
            for seg in np.split(P, np.flatnonzero(gap)[1:]):
                if len(seg) > 1:
                    ax.plot(seg[:, 0], seg[:, 1], ":", color="#2166ac", lw=1.2)
        for t in self.triples():
            ax.plot(t["beta"], t["gamma"], "o", ms=ms, zorder=5, color="#b2182b",
                    mfc="#b2182b" if t["exact"] else "none")
        ax.axhline(0, color="#888888", lw=0.5, zorder=0)
        hand = [Patch(facecolor=c, edgecolor="#999999", label=DISPLAY.get(k, k)) for k, c in zip(keys, cols)]
        hand += [Line2D([], [], color="k", label="first order"), Line2D([], [], color="k", ls="--", label="continuous"),
                 Line2D([], [], color="#2166ac", ls=":", lw=1.2, label="class-ansatz ridge (kink)"),
                 Line2D([], [], marker="o", ls="", color="#b2182b", label="triple point"),
                 Line2D([], [], marker="o", ls="", color="#b2182b", mfc="none", label="triple point (grid estimate)")]
        ax.set_title(self.title(), fontsize=10)
        ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$\gamma$")
        ax.set_xlim(self.bs[0], self.bs[-1]); ax.set_ylim(min(self.gs), max(self.gs))
        return hand


def main(bases):
    if not bases:
        found = {p.name[:-9] for d in (HERE / "results", HERE / "remote" / "results") for p in d.glob("*_scan.pkl")}
        bases = sorted(b for b in found if any((d / f"{b}_edges.pkl").exists() for d in (HERE / "results", HERE / "remote" / "results")))
    (HERE / "figures" / "clean").mkdir(parents=True, exist_ok=True)
    sumf = HERE / "results" / "summary.json"
    allsum = json.load(open(sumf)) if sumf.exists() else {}
    for b in bases:
        Dg = Diagram(b)
        allsum[b] = Dg.summary()
        Dg.plot(HERE / "figures" / "clean" / b)
        print(b, "|", "; ".join(f"{p['name']} [{p['points']}]" for p in allsum[b]["phases"]))
        for t in allsum[b]["triple_points"]:
            print(f"    TP ({t['beta']:.4f}, {t['gamma']:.4f}){'' if t['exact'] else ' ~grid'}: " + " / ".join(t["phases"]))
    json.dump(allsum, open(sumf, "w"), indent=1)
    with open(HERE / "results" / "summary.md", "w") as f:
        for b, s in sorted(allsum.items()):
            f.write(f"## {b} (adjoint {s['adjoint_label']})\n\nwindow beta {s['window']['beta']}, gamma {s['window']['gamma']}; "
                    f"{s['unresolved_points']} grid points in islands smaller than {ISLAND} points (unresolved)\n\n")
            f.write("| phase | grid points | beta range | gamma range |\n|---|---|---|---|\n")
            for p in s["phases"]:
                f.write(f"| {p['name']} | {p['points']} | {p['beta'][0]:.2f}-{p['beta'][1]:.2f} | {p['gamma'][0]:.2f}-{p['gamma'][1]:.2f} |\n")
            f.write("\n| triple point (beta, gamma) | phases |\n|---|---|\n")
            for t in s["triple_points"]:
                f.write(f"| ({t['beta']:.4f}, {t['gamma']:.4f}){'' if t['exact'] else ' (grid)'} | {' / '.join(t['phases'])} |\n")
            f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
