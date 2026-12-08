"""Refine a finished diagram (diagram.py output) without a new global scan.

    python trace.py NAME ADJ [--np N] [--refine 4] [--sweeps 40] [--resume] [--stable N]

1. sweep  : every grid point with a neighbour in another phase is re-minimized from the minima of its
            8 neighbours and the lowest minimum kept, repeated until nothing changes (a phase the global
            scan missed spreads by one cell per sweep). Near-degenerate states (free energies within ~0.01) otherwise flip from
            point to point, depending on which start a point happened to get.
2. fine   : every boundary between two grid points is resolved on `refine` x finer parallel
            lines. On each short segment both phases are continued towards each other and the
            crossing of their free energies is solved (first order); if one phase cannot be
            continued, the segment is marked continuous.
Writes results/NAME_adjADJ_trace.pkl = dict(rows=updated scan rows, fine=[dict(P, kind, u, v)]),
where u, v are the grid points on either side; postprocess.py uses it when present.

After every sweep the rows are saved to results/NAME_adjADJ_sweep_rows.pkl; --resume continues from
it if it is newer than the trace. Creating results/NAME_adjADJ.stop_sweeps ends the sweeps after the
current one (the fine stage still runs); --stable N ends them after N sweeps in a row without a phase
change.
"""
import argparse, os, pickle, sys
from pathlib import Path
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2] / "core"))
import diagram as dg  # noqa: E402

SIG = CLS = MUL = None
GAIN = 1e-6
FPTOL = 0.05  # neighbouring states closer than this (L1 of sorted top weights) are treated as the same state
BIG = 1e-3   # the sweep stops when no point changes phase and none is lowered by more than this  # a neighbour's state replaces a point's only if it lowers F by more than this (minimizer noise is ~1e-7)
SPAN = 1.5   # each fine segment extends this many grid cells beyond the two grid points   # conjugacy-class signature of each element (power traces)


def _init(name, adj):
    """Real-class signature (Re tr of powers in both reps: g, its conjugates and g^-1 share it; the
    class ansatz uses real sources, so it is constant on these sets) and the group product table."""
    global SIG, CLS, MUL
    dg._init(name, adj)
    S = dg.S
    sig, P, Q = [], np.repeat(np.eye(S.DF.shape[1])[None], S.n, 0), np.repeat(np.eye(S.DA.shape[1])[None], S.n, 0)
    for _ in range(6):
        P = P @ S.DF; Q = Q @ S.DA
        sig += [np.real(np.trace(P, axis1=1, axis2=2)), np.real(np.trace(Q, axis1=1, axis2=2))]
    _, SIG = np.unique(np.round(np.array(sig).T, 6), axis=0, return_inverse=True)
    SIG = SIG.ravel()
    CLS = [np.flatnonzero(SIG == c) for c in np.unique(SIG)]
    MUL = {}


def shift_perm(g0):
    """perm[g] = index of g0 g (D_F is faithful)."""
    if g0 not in MUL:
        S = dg.S; F = S.DF.reshape(S.n, -1)
        prod = (S.DF[g0] @ S.DF).reshape(S.n, -1)
        MUL[g0] = np.argmax(np.real(prod @ F.conj().T), axis=1)
    return MUL[g0]


def is_class(x, b, ga, tol=1e-6):
    """Does the state have the free energy of a class-function state? The state is shifted so that its
    largest weight sits on the identity (a frozen state peaked on any single element is the ordered
    state), averaged over real classes, and the free energies compared. Comparing log-weights instead
    fails deep in the ordered phase, where weights ~e^-30 are left anywhere by the minimizer."""
    xs = x[shift_perm(int(np.argmax(x)))]
    lq = np.empty_like(xs)
    for m in CLS:   # log of the class-averaged weight, in log space (weights ~e^-1000 must not underflow)
        lq[m] = logsumexp(xs[m]) - np.log(len(m))
    gm = dg.S.gm
    return gm.fg(lq, b, ga)[0] - gm.fg(x, b, ga)[0] < tol


def category(x, b, ga):
    """Phase category used for continuation: disordered, subgroup H, class-ordered, non-class."""
    top, gen = dg.S.label(x)
    if top == dg.S.n:
        return ("D",)
    if top == gen and top > 1:
        return ("H", top)
    return ("O",) if top == 1 and is_class(x, b, ga) else ("NC",)


# ---- 1. neighbour sweep ---------------------------------------------------------------------
def fingerprint(x, k=8):
    """Largest k weights, sorted: invariant under relabelling the group elements."""
    q = np.exp(x - x.max()); q /= q.sum()
    return np.sort(q)[::-1][:k]


def sweep_row(args):
    i, rows, cats, fps = args
    S = dg.S
    out = []
    for j, p in enumerate(rows[i]):
        best = (p["F"], p["x"])
        nb = [(k, l) for k in range(max(0, i - 1), min(len(rows), i + 2)) for l in range(max(0, j - 1), min(len(rows[0]), j + 2))]
        # skip a point only if all its neighbours are in the same phase AND in nearly the same state; a lower
        # minimum of the same phase must also be able to spread through the inside of a region
        if len({cats[k][l] for k, l in nb}) == 1 and max(np.abs(fps[k][l] - fps[i][j]).sum() for k, l in nb) < FPTOL:
            out.append(p); continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                k, l = i + di, j + dj
                if (di or dj) and 0 <= k < len(rows) and 0 <= l < len(rows[0]):
                    F, x = S.minimize(rows[k][l]["x"], p["beta"], p["gamma"])
                    if F < best[0] - GAIN:
                        best = (F, x)
        q = dict(p); q["F"], q["x"] = best
        q["lab"] = S.label(best[1]); q["cls"] = (q["Fc"] - q["F"]) < 1e-7
        out.append(q)
    return out


# ---- 2. fine boundaries ---------------------------------------------------------------------
def follow(x, cat, P0, P1, n):
    out = []
    for s in np.linspace(0, 1, n + 1):
        P = P0 + s * (P1 - P0)
        F, y = dg.S.minimize(x, *P)
        if category(y, *P) != cat:
            break
        out.append((s, F, y)); x = y
    return out


def fine_edge(args):
    P0, P1, x0, x1, u, v, n = args
    c0, c1 = category(*x0), category(*x1)
    F0, y0 = dg.S.minimize(x0[0], *P0); F1, y1 = dg.S.minimize(x1[0], *P1)
    if category(y0, *P0) != c0 or category(y1, *P1) != c1:
        return None
    A = follow(y0, c0, P0, P1, n); B = [(1 - s, F, y) for s, F, y in follow(y1, c1, P1, P0, n)][::-1]
    sa = {round(s, 6): (F, y) for s, F, y in A}; sb = {round(s, 6): (F, y) for s, F, y in B}
    common = sorted(set(sa) & set(sb))
    if len(common) >= 2:
        d = [sa[s][0] - sb[s][0] for s in common]
        for i in range(len(common) - 1):
            if np.sign(d[i]) != np.sign(d[i + 1]):
                a, b = common[i], common[i + 1]
                f = lambda s: dg.S.minimize(sa[a][1], *(P0 + s * (P1 - P0)))[0] - dg.S.minimize(sb[b][1], *(P0 + s * (P1 - P0)))[0]
                try:
                    s = brentq(f, a, b, xtol=1e-7)
                except ValueError:
                    s = 0.5 * (a + b)
                # first order only if two distinct states coexist at the crossing; at a continuous
                # transition they merge and F_a - F_b -> 0 smoothly, so its sign is noise
                Pm = P0 + s * (P1 - P0)
                ya = dg.S.minimize(sa[a][1], *Pm)[1]; yb = dg.S.minimize(sb[b][1], *Pm)[1]
                pa = np.exp(ya - ya.max()); pa /= pa.sum(); pb = np.exp(yb - yb.max()); pb /= pb.sum()
                jump = np.abs(np.sort(pa) - np.sort(pb)).sum()   # shift-invariant distance
                return dict(P=Pm.tolist(), kind="first" if jump > 0.02 else "continuous", u=u, v=v, jump=float(jump))
        return None   # both phases exist all along and never cross: no boundary on this segment
    # one phase stops existing: the boundary is where its continuation ends
    s_end = A[-1][0] if A else 0.0
    s_beg = B[0][0] if B else 1.0
    s = 0.5 * (s_end + s_beg) if s_beg >= s_end else s_end
    # continuous only if the two states meet where one of them ends; otherwise the end is a
    # spinodal and the transition is a (spinodal-limited) jump
    jump = np.nan
    if A and B:
        ya, yb = A[-1][2], B[0][2]
        pa = np.exp(ya - ya.max()); pa /= pa.sum(); pb = np.exp(yb - yb.max()); pb /= pb.sum()
        jump = float(np.abs(np.sort(pa) - np.sort(pb)).sum())
    kind = "continuous" if (np.isfinite(jump) and jump < 0.05) else "first"
    return dict(P=(P0 + s * (P1 - P0)).tolist(), kind=kind, u=u, v=v, jump=jump)


def fine_jobs(D, cats, refine, n):
    bs, gs = D["bs"], D["gs"]; db, dgm = bs[1] - bs[0], gs[1] - gs[0]
    rows = D["rows"]; jobs = []
    nb, ng = len(bs), len(gs)
    for i in range(nb):
        for j in range(ng):
            for di, dj in ((0, 1), (1, 0)):
                k, l = i + di, j + dj
                if k >= nb or l >= ng or cats[i][j] == cats[k][l]:
                    continue
                p0, p1 = rows[i][j], rows[k][l]
                x0, x1 = (p0["x"], p0["beta"], p0["gamma"]), (p1["x"], p1["beta"], p1["gamma"])
                for r in range(-(refine // 2), refine - refine // 2):
                    off = r / refine
                    if dj:   # segment along gamma at shifted beta
                        b = bs[i] + off * db
                        if not bs[0] <= b <= bs[-1]:
                            continue
                        P0, P1 = np.array([b, gs[j] - SPAN * dgm]), np.array([b, gs[l] + SPAN * dgm])
                    else:    # segment along beta at shifted gamma
                        ga = gs[j] + off * dgm
                        if not min(gs) <= ga <= max(gs):
                            continue
                        P0, P1 = np.array([max(bs[0], bs[i] - SPAN * db), ga]), np.array([bs[k] + SPAN * db, ga])
                    jobs.append((P0, P1, x0, x1, (i, j), (k, l), n))
    return jobs


def fine_cell(args):
    """Minimize at the (refine+1)^2 points of one boundary cell from its four corner states."""
    (i, j), corners, bs2, gs2 = args
    out = []
    for b in bs2:
        for ga in gs2:
            best = None
            for x in corners:
                F, y = dg.S.minimize(x, b, ga)
                if best is None or F < best[0] - 1e-10:
                    best = (F, y)
            y = best[1]
            out.append(dict(beta=float(b), gamma=float(ga), F=best[0], x=y, lab=dg.S.label(y), cls=is_class(y, b, ga)))
    return (i, j), out


def _cats_row(r):
    return [category(p["x"], p["beta"], p["gamma"]) for p in r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("adj", type=int)
    ap.add_argument("--np", type=int, default=os.cpu_count()); ap.add_argument("--refine", type=int, default=4)
    ap.add_argument("--sweeps", type=int, default=40); ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stable", type=int, default=0,
                    help="also stop after this many consecutive sweeps with no phase change (0: off)")
    a = ap.parse_args()
    base = f"{a.name}_adj{a.adj}"
    src = HERE / "results" / f"{base}_scan.pkl"
    if not src.exists():
        src = HERE / "remote" / "results" / f"{base}_scan.pkl"
    D = pickle.load(open(src, "rb"))
    ckpt = HERE / "results" / f"{base}_sweep_rows.pkl"   # rows after the last finished sweep
    stop = HERE / "results" / f"{base}.stop_sweeps"       # touch this file to end the sweeps after the current one
    if a.resume:   # continue the sweep from the rows of an earlier trace, or of an interrupted sweep
        tp = HERE / "results" / f"{base}_trace.pkl"
        src_rows = ckpt if ckpt.exists() and (not tp.exists() or ckpt.stat().st_mtime > tp.stat().st_mtime) else tp
        D["rows"] = pickle.load(open(src_rows, "rb"))["rows"]
        print(base, f"resuming from {src_rows.name}", flush=True)
        sp = HERE / "results" / f"{base}_spot_states.pkl"
        if sp.exists():   # better minima found by spotcheck.py: adopt them, the sweep spreads them
            _init(a.name, a.adj); n = 0
            where = {(round(p["beta"], 9), round(p["gamma"], 9)): (i, j) for i, r in enumerate(D["rows"]) for j, p in enumerate(r)}
            for s_ in pickle.load(open(sp, "rb")):
                i, j = where[(round(s_["beta"], 9), round(s_["gamma"], 9))]
                p = D["rows"][i][j]
                F, x = dg.S.minimize(s_["x"], p["beta"], p["gamma"])
                if F < p["F"] - GAIN:
                    q = dict(p); q["F"], q["x"] = F, x; q["lab"] = dg.S.label(x); q["cls"] = (q["Fc"] - F) < 1e-7
                    D["rows"][i][j] = q; n += 1
            print(base, f"{n} spot-check states adopted", flush=True)
    with Pool(a.np, initializer=_init, initargs=(a.name, a.adj)) as P:
        quiet = 0
        for s in range(a.sweeps):
            old = [[p["F"] for p in r] for r in D["rows"]]
            cats = P.map(_cats_row, D["rows"])
            fps = [[fingerprint(p["x"]) for p in r] for r in D["rows"]]
            D["rows"] = P.map(sweep_row, [(i, D["rows"], cats, fps) for i in range(len(D["rows"]))], chunksize=1)
            nch = sum(p["F"] < f - GAIN for r, fr in zip(D["rows"], old) for p, f in zip(r, fr))
            nbig = sum(p["F"] < f - BIG for r, fr in zip(D["rows"], old) for p, f in zip(r, fr))
            new = P.map(_cats_row, D["rows"])
            ncat = sum(c != d for r, q in zip(cats, new) for c, d in zip(r, q))
            print(base, f"sweep {s + 1}: {nch} points lowered ({nbig} by > {BIG}), {ncat} changed phase", flush=True)
            tmp = ckpt.with_suffix(".tmp"); pickle.dump(dict(rows=D["rows"], sweep=s + 1), open(tmp, "wb")); tmp.rename(ckpt)
            if ncat == 0 and nbig == 0:   # what is left only moves points between near-degenerate minima
                break
            quiet = quiet + 1 if ncat == 0 else 0
            if a.stable and quiet >= a.stable:   # the phase map is settled; only within-phase drift is left
                print(base, f"sweeps stopped: no phase change in {quiet} sweeps", flush=True)
                break
            if stop.exists():
                stop.unlink(); print(base, "sweeps stopped by request", flush=True)
                break
        cats = P.map(_cats_row, D["rows"])
        bs, gs = D["bs"], D["gs"]; R = a.refine
        cell_jobs = []
        for i in range(len(bs) - 1):
            for j in range(len(gs) - 1):
                cs = {cats[i][j], cats[i + 1][j], cats[i][j + 1], cats[i + 1][j + 1]}
                if len(cs) > 1:
                    corners = [D["rows"][a_][c_]["x"] for a_, c_ in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))]
                    cell_jobs.append(((i, j), corners, np.linspace(bs[i], bs[i + 1], R + 1), np.linspace(gs[j], gs[j + 1], R + 1)))
        print(base, f"{len(cell_jobs)} boundary cells", flush=True)
        cells = dict(P.map(fine_cell, cell_jobs, chunksize=2))
        jobs = fine_jobs(D, cats, a.refine, a.steps)
        print(base, f"{len(jobs)} fine segments", flush=True)
        fine = [e for e in P.map(fine_edge, jobs, chunksize=4) if e is not None]
    pickle.dump(dict(rows=D["rows"], fine=fine, cells=cells, refine=a.refine), open(HERE / "results" / f"{base}_trace.pkl", "wb"))
    from collections import Counter
    print(base, "trace done:", Counter(e["kind"] for e in fine), flush=True)


if __name__ == "__main__":
    main()
