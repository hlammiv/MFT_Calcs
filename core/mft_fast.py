"""Fast mean-field solver for lattice gauge theory with a finite gauge group.

Same free energy as ``main.py``::

    c(h,k) = ln sum_classes |C| exp(h fF + k fA),   fF = Re chi_F / nF,  fA = Re chi_A / nA
    t = dc/dh = <fF>,   u = dc/dk = <fA>
    F(h,k; beta,gamma) = d[-c + t h + u k] - (d/2)(d-1)[beta t^4 + gamma u^4]

Two facts make this fast:

1. F is linear in the couplings, F = A(h,k) - beta B(h,k) - gamma C(h,k). A, B and C are
   tabulated once on an (h,k) grid, and the best grid point for every (beta, gamma) comes
   from one batched argmin. Only lower-convex-hull vertices of (B, C, A) can ever win, so
   the table is pruned to those first.
2. grad F = d S r, where S = Cov(fF, fA) is positive definite and
   r = (h - 2(d-1) beta t^3, k - 2(d-1) gamma u^3). Stationary points are exactly r = 0,
   which a batched Newton iteration solves to machine precision. At a solution the Hessian
   is d (S - S D S) with D = diag(6(d-1) beta t^2, 6(d-1) gamma u^2), which is used to keep
   only minima.

Neighbouring grid points' solutions are also tried as Newton starts, so the solver does not
stay stuck in a metastable basin. First-order phase boundaries along gamma are located by
bisecting on F_left_branch - F_right_branch, following each branch with warm-started Newton.

Normalisation: by default fF and fA are divided by the character of the identity (the
dimension of each representation). ``legacy=True`` reproduces ``main.py``: the fundamental
is divided by 4, and the adjoint by ADJOINT_DIMS, or by 1 if that key is missing.

Groups come from ``group_files/groups.json``. "ZN" (e.g. "Z6") builds the cyclic group, with
the charge-1 character as the fundamental and the charge-2 character as the second
("adjoint") coupling.

Usage::

    python mft_fast.py --group A5 --beta 7.8 9.5 63 --gamma -11.8 3.8 400 --legacy
"""
import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.special import logsumexp

GROUPS_JSON = Path(__file__).resolve().parent / "group_files" / "groups.json"


class Group:
    def __init__(self, name, adj_idx=0, d=4, legacy=False, groups_json=GROUPS_JSON):
        self.name, self.d, self.adj_idx = name, d, adj_idx
        m = re.fullmatch(r"Z(\d+)", name)
        if m:
            N = int(m.group(1))
            n = np.arange(N)
            fF, fA, sizes = np.cos(2 * np.pi * n / N), np.cos(4 * np.pi * n / N), np.ones(N)
            nF = nA = 1.0
            self.adjoint_label = "charge 2"
        else:
            G = json.load(open(groups_json))[name]
            fF = np.real(np.array(G["FUNDAMENTAL_REP"], dtype=complex))
            A = G["ADJOINT_REP"]
            dims = G.get("ADJOINT_DIMS")
            if isinstance(A[0], list):  # nested even when MULT_ADJOINT is false (2_A7, G6)
                A = A[adj_idx]
            if isinstance(dims, list):
                dims = dims[adj_idx]
            fA = np.real(np.array(A, dtype=complex))
            sizes = np.array(G["SIZE"], float)
            labels = G.get("ADJOINT_LABEL")
            self.adjoint_label = labels[adj_idx] if isinstance(labels, list) else fA.tolist()
            if legacy:
                nF, nA = 4.0, float(dims) if dims is not None else 1.0
            else:
                nF, nA = fF[0], fA[0]
        self.nF, self.nA = float(nF), float(nA)
        self.fF, self.fA = fF / nF, fA / nA
        self.lw = np.log(sizes)
        self.t_max, self.u_max = np.abs(self.fF).max(), np.abs(self.fA).max()
        # F(h,k) = F(-h,k) when some class map sends fF -> -fF and keeps fA and |C|
        # (e.g. a central element of order 2 acting as -1 in the fundamental, or even-N Z_N).
        key = lambda x: sorted(zip(np.round(x, 10), np.round(self.fA, 10), np.round(self.lw, 10)))
        self.h_symmetric = key(self.fF) == key(-self.fF)
        # At h = 0, F(0,k) = F(0,-k) when the (fA, |C|) multiset is symmetric under fA -> -fA
        # (e.g. Z4: fA = +1,-1,+1,-1). Used to put degenerate copies in a canonical k >= 0 form.
        keyA = lambda x: sorted(zip(np.round(x, 10), np.round(self.lw, 10)))
        self.k_symmetric_at_h0 = keyA(self.fA) == keyA(-self.fA)

    # -- class sums, batched over arrays h, k of any (equal) shape ------------------------
    def moments(self, h, k, second=False):
        a = self.lw + np.multiply.outer(h, self.fF) + np.multiply.outer(k, self.fA)
        c = logsumexp(a, axis=-1)
        p = np.exp(a - c[..., None])
        t, u = p @ self.fF, p @ self.fA
        if not second:
            return c, t, u
        sFF = p @ self.fF**2 - t * t
        sFA = p @ (self.fF * self.fA) - t * u
        sAA = p @ self.fA**2 - u * u
        return c, t, u, sFF, sFA, sAA

    def free_energy(self, h, k, beta, gamma):
        c, t, u = self.moments(h, k)
        d = self.d
        return d * (-c + t * h + u * k) - 0.5 * d * (d - 1) * (beta * t**4 + gamma * u**4)

    def gradient(self, h, k, beta, gamma):
        c, t, u, sFF, sFA, sAA = self.moments(h, k, second=True)
        q = 2 * (self.d - 1)
        rh, rk = h - q * beta * t**3, k - q * gamma * u**3
        return self.d * np.array([sFF * rh + sFA * rk, sFA * rh + sAA * rk])

    def derivs(self, h, k, beta, gamma):
        """Analytic derivatives of a stationary point (h, k) along the couplings.

        Implicit differentiation of r = (h - q beta t^3, k - q gamma u^3) = 0 with q = 2(d-1):
        J dx = (q t^3, 0) d(beta) + (0, q u^3) d(gamma), with J = I - D S. Returns a dict with
        t, u, the four moments' derivatives d{h,k,t,u}/d{beta,gamma}, and the order parameter
        mu = 1 + u - 2t^2 (main.py convention) with its gamma derivative. Exact where numerical
        differences across a branch switch are not."""
        c, t, u, sFF, sFA, sAA = self.moments(h, k, second=True)
        q = 2 * (self.d - 1)
        Dh, Dk = 3 * q * beta * t**2, 3 * q * gamma * u**2
        j11, j12, j21, j22 = 1 - Dh * sFF, -Dh * sFA, -Dk * sFA, 1 - Dk * sAA
        det = j11 * j22 - j12 * j21
        out = dict(t=t, u=u, mu=1 + u - 2 * t**2)
        for name, r1, r2 in (("beta", q * t**3, 0.0 * t), ("gamma", 0.0 * u, q * u**3)):
            dh = (j22 * r1 - j12 * r2) / det
            dk = (-j21 * r1 + j11 * r2) / det
            dt, du = sFF * dh + sFA * dk, sFA * dh + sAA * dk
            out.update({f"dh_d{name}": dh, f"dk_d{name}": dk, f"dt_d{name}": dt, f"du_d{name}": du,
                        f"dmu_d{name}": du - 4 * t * dt})
        return out

    def canonical(self, h, k):
        """Representative of a symmetry-degenerate pair: |h| when h_symmetric, and |k| at h = 0
        when k_symmetric_at_h0."""
        h, k = np.array(h, float), np.array(k, float)
        if self.h_symmetric:
            h = np.abs(h)
        if self.k_symmetric_at_h0:
            k = np.where(np.abs(h) < 1e-9, np.abs(k), k)
        return h, k

    # -- batched Newton on r(h, k) = 0 ------------------------------------------------------
    def newton(self, h, k, beta, gamma, iters=80, tol=1e-12, max_step=5.0):
        h, k = np.array(h, float), np.array(k, float)
        q = 2 * (self.d - 1)
        for _ in range(iters):
            c, t, u, sFF, sFA, sAA = self.moments(h, k, second=True)
            rh, rk = h - q * beta * t**3, k - q * gamma * u**3
            if np.max(np.abs(rh) + np.abs(rk), initial=0) < tol:
                break
            Dh, Dk = 3 * q * beta * t**2, 3 * q * gamma * u**2
            j11, j12, j21, j22 = 1 - Dh * sFF, -Dh * sFA, -Dk * sFA, 1 - Dk * sAA  # J = I - D S
            det = j11 * j22 - j12 * j21
            ok = np.abs(det) > 1e-14
            safe = np.where(ok, det, 1.0)
            dh = np.where(ok, (j22 * rh - j12 * rk) / safe, 0.0)
            dk = np.where(ok, (-j21 * rh + j11 * rk) / safe, 0.0)
            scale = np.maximum(1.0, np.hypot(dh, dk) / max_step)  # trust region
            h, k = h - dh / scale, k - dk / scale
        c, t, u, sFF, sFA, sAA = self.moments(h, k, second=True)
        res = np.abs(h - q * beta * t**3) + np.abs(k - q * gamma * u**3)
        Dh, Dk = 3 * q * beta * t**2, 3 * q * gamma * u**2
        H11 = sFF - (sFF * Dh * sFF + sFA * Dk * sFA)  # Hessian / d = S - S D S
        H12 = sFA - (sFF * Dh * sFA + sFA * Dk * sAA)
        H22 = sAA - (sFA * Dh * sFA + sAA * Dk * sAA)
        is_min = (H11 >= -1e-10) & (H22 >= -1e-10) & (H11 * H22 - H12**2 >= -1e-12)
        F = self.free_energy(h, k, beta, gamma)
        good = (res < 1e-8) & is_min & np.isfinite(F)
        return h, k, F, good

    # -- seeding --------------------------------------------------------------------------
    def seed_table(self, beta_max, gamma_max, n=(301, 301)):
        q = 2 * (self.d - 1)
        hm = q * abs(beta_max) * self.t_max**3 + 1
        km = q * abs(gamma_max) * self.u_max**3 + 1
        hg, kg = np.meshgrid(np.linspace(-hm, hm, n[0]), np.linspace(-km, km, n[1]), indexing="ij")
        h, k = hg.ravel(), kg.ravel()
        c, t, u = self.moments(h, k)
        d = self.d
        A = d * (-c + t * h + u * k)
        B = 0.5 * d * (d - 1) * t**4
        C = 0.5 * d * (d - 1) * u**4
        try:
            hull = ConvexHull(np.c_[B, C, A], qhull_options="QJ")
            keep = np.unique(hull.simplices[hull.equations[:, 2] < 0])  # lower hull in A
        except Exception:  # degenerate (e.g. Z2, where C is constant): use the full table
            keep = np.arange(h.size)
        return h[keep], k[keep], A[keep], B[keep], C[keep]

    # -- full (beta, gamma) grid ----------------------------------------------------------
    def solve(self, betas, gammas, seed_n=(301, 301), sweeps=4, chunk=2048):
        betas, gammas = np.asarray(betas, float), np.asarray(gammas, float)
        sh, sk, A, B, C = self.seed_table(np.abs(betas).max(), np.abs(gammas).max(), seed_n)
        BB, GG = np.meshgrid(betas, gammas, indexing="ij")
        shape, b, g = BB.shape, BB.ravel(), GG.ravel()
        idx = np.empty(b.size, int)
        for s in range(0, b.size, chunk):
            sl = slice(s, s + chunk)
            idx[sl] = np.argmin(A[None] - b[sl, None] * B[None] - g[sl, None] * C[None], axis=1)
        h, k, F, good = self.newton(sh[idx], sk[idx], b, g)
        F = np.where(good, F, np.inf)
        h, k = self.canonical(h, k)
        for _ in range(sweeps):  # continuation: neighbours' solutions as starts
            changed = 0
            for ax in range(BB.ndim):
                for step in (1, -1):
                    h0 = np.roll(h.reshape(shape), step, axis=ax).ravel()
                    k0 = np.roll(k.reshape(shape), step, axis=ax).ravel()
                    m = np.flatnonzero(np.abs(h0 - h) + np.abs(k0 - k) > 1e-6)
                    if m.size == 0:
                        continue
                    h1, k1, F1, ok = self.newton(h0[m], k0[m], b[m], g[m])
                    better = ok & (F1 < F[m] - 1e-12)
                    mm = m[better]
                    h[mm], k[mm], F[mm] = h1[better], k1[better], F1[better]
                    changed += mm.size
                    h, k = self.canonical(h, k)
            if changed == 0:
                break
        c, t, u = self.moments(h, k)
        out = dict(beta=BB, gamma=GG, h=h, k=k, F=F, t=t, u=u)
        return {key: (v.reshape(shape) if v.size == b.size else v) for key, v in out.items()}

    # -- first-order boundaries along gamma at fixed beta ---------------------------------
    def boundaries(self, R, iters=50):
        """Bisect every gamma-edge whose endpoints lie on different branches.

        Returns an array of rows (beta, gamma*, kind, bracket_width). kind 1 means the two
        minima coexist at both ends of the final bracket (first order). kind 2 means the left
        branch stops being a minimum inside the interval (a spinodal-limited jump).
        Continuous transitions are not detected here."""
        Bg, Gg, H, K = R["beta"], R["gamma"], R["h"], R["k"]
        i, j = np.nonzero(np.abs(np.diff(H, axis=1)) + np.abs(np.diff(K, axis=1)) > 1e-6)
        b, gl, gr = Bg[i, j], Gg[i, j].copy(), Gg[i, j + 1].copy()
        hl, kl, hr, kr = H[i, j].copy(), K[i, j].copy(), H[i, j + 1].copy(), K[i, j + 1].copy()
        h1, k1, F1, ok = self.newton(hl, kl, b, gr)
        keep = ~ok | (np.abs(h1 - hr) + np.abs(k1 - kr) > 1e-6)
        # drop symmetry-related copies: the two branches have equal F at both ends
        h2, k2, F2, ok2 = self.newton(hr, kr, b, gl)
        Fl, Fr = self.free_energy(hl, kl, b, gl), self.free_energy(hr, kr, b, gr)
        degenerate = ok & ok2 & (np.abs(F1 - Fr) < 1e-9) & (np.abs(F2 - Fl) < 1e-9)
        keep &= ~degenerate
        b, gl, gr, hl, kl, hr, kr, ok = (x[keep] for x in (b, gl, gr, hl, kl, hr, kr, ok))
        for _ in range(iters):
            gm = 0.5 * (gl + gr)
            ha, ka, Fa, oka = self.newton(hl, kl, b, gm, iters=25)
            hb, kb, Fb, okb = self.newton(hr, kr, b, gm, iters=25)
            Fa, Fb = np.where(oka, Fa, np.inf), np.where(okb, Fb, np.inf)
            left = Fa <= Fb
            gl, gr = np.where(left, gm, gl), np.where(left, gr, gm)
            hl, kl = np.where(left, ha, hl), np.where(left, ka, kl)
            hr, kr = np.where(~left, hb, hr), np.where(~left, kb, kr)
        return np.c_[b, 0.5 * (gl + gr), np.where(ok, 1, 2), gr - gl]


def order_parameter(R):
    """Same definition as main.py: 1 + u - 2 t^2."""
    return 1 + R["u"] - 2 * R["t"] ** 2


def to_main_format(group, R, bnd=None):
    """Dictionary laid out like main.py's output, plus extra fields."""
    nb = R["beta"].shape[0]
    out = {
        "group_name": group.name,
        "beta_range": R["beta"][:, 0].tolist(),
        "gamma_range": R["gamma"].tolist(),
        "order_parameter": order_parameter(R).tolist(),
        "u_critical": R["u"].tolist(),
        "crits_hk": [np.c_[R["h"][i], R["k"][i]].tolist() for i in range(nb)],
        "adjoint_dim": group.nA,
        "adjoint_rep_label": group.adjoint_label,
        # extras
        "solver": "mft_fast",
        "fundamental_norm": group.nF,
        "spacetime_dim": group.d,
        "t": R["t"].tolist(),
        "free_energy": R["F"].tolist(),
    }
    if bnd is not None:
        out["boundaries"] = {"beta": bnd[:, 0].tolist(), "gamma": bnd[:, 1].tolist(), "kind": bnd[:, 2].astype(int).tolist()}
    return out


def write_json_atomic(obj, path):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)  # a half-written file never takes the real name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--group", required=True, help="key in groups.json, or ZN, e.g. Z6")
    p.add_argument("--adj-idx", type=int, default=0, help="which adjoint for MULT_ADJOINT groups")
    p.add_argument("--beta", nargs=3, type=float, metavar=("MIN", "MAX", "N"), required=True)
    p.add_argument("--gamma", nargs=3, type=float, metavar=("MIN", "MAX", "N"), required=True)
    p.add_argument("--dim", type=int, default=4, help="spacetime dimension d")
    p.add_argument("--legacy", action="store_true", help="main.py normalisation (fundamental /4, adjoint /ADJOINT_DIMS or 1)")
    p.add_argument("--no-boundaries", action="store_true")
    p.add_argument("--out", help="output JSON (default data_FAST_for_<group>.json)")
    a = p.parse_args(argv)
    grp = Group(a.group, a.adj_idx, a.dim, a.legacy)
    betas = np.linspace(a.beta[0], a.beta[1], int(a.beta[2]))
    gammas = np.linspace(a.gamma[0], a.gamma[1], int(a.gamma[2]))
    R = grp.solve(betas, gammas)
    bnd = None if a.no_boundaries else grp.boundaries(R)
    out = a.out or f"data_FAST_for_{a.group}.json"
    write_json_atomic(to_main_format(grp, R, bnd), out)
    nfail = int(np.sum(~np.isfinite(R["F"])))
    print(f"{a.group}: {R['F'].size} points -> {out}" + (f"; {len(bnd)} boundary points" if bnd is not None else "")
          + (f"; WARNING {nfail} points without a converged minimum" if nfail else ""))


if __name__ == "__main__":
    main()
