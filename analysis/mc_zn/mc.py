"""Heat-bath Monte Carlo for 4D Z_N lattice gauge theory with the mixed action

    S = - sum_p [ beta cos(theta_p) + gamma cos(2 theta_p) ],   theta_p = 2 pi n_p / N,

the same normalisation as core/mft_fast.py for "ZN" (fundamental = charge 1, "adjoint" = charge 2,
n_F = n_A = 1; F_MF = ... - (d/2)(d-1)[beta t^4 + gamma u^4], i.e. 6 plaquettes per site).

Links U[mu, x0, x1, x2, x3] are integers mod N. Exact heat bath: the conditional distribution of one
link is prod over its 6 plaquettes exp(w(n_p)), w(n) = beta cos(2 pi n/N) + gamma cos(4 pi n/N).
Links of one direction and one site parity do not share plaquettes, so they are updated together
(8 sub-sweeps per sweep). Periodic boundaries.

Measurements (per configuration, per plane orientation where it matters):
  c1, c2   plane averages of cos theta_p, cos 2 theta_p           (6 each)
  s1, s2   plane averages of sin theta_p, sin 2 theta_p           (6 each; C-odd)
  f0       fraction of plaquettes with n_p = 0
  W11, W12, W22  Wilson loops (averaged over all planes, orientations)
  h0..h{N-1}     histogram of n_p (later runs only)
"""
import numpy as np

PAIRS = [(m, n) for m in range(4) for n in range(m + 1, 4)]


def sh(A, mu, k=1):
    """A(x + k mu)."""
    return np.roll(A, -k, axis=mu)


class ZN:
    def __init__(self, N, L, beta, gamma, seed=0):
        self.N, self.L = N, L
        self.rng = np.random.default_rng(seed)
        self.U = np.zeros((4, L, L, L, L), dtype=np.int64)
        x = np.indices((L,) * 4)
        self.par = (x.sum(0) % 2).astype(bool)
        self.x = x
        self.set_coupling(beta, gamma)

    def set_coupling(self, beta, gamma):
        self.beta, self.gamma = beta, gamma
        n = np.arange(self.N)
        self.w = beta * np.cos(2 * np.pi * n / self.N) + gamma * np.cos(4 * np.pi * n / self.N)

    # ---- starts ------------------------------------------------------------------------
    def hot(self):
        self.U = self.rng.integers(0, self.N, self.U.shape)

    def cold(self):
        self.U[:] = 0

    def flux(self, m=1, signs=None):
        """Uniform flux n_p = s m in every plane (mu<nu), 't Hooft-style construction.
        Consistent on the torus only if m L^2 = 0 mod N."""
        L, N = self.L, self.N
        self.U[:] = 0
        signs = np.ones(6, int) if signs is None else signs
        for (a, b), s in zip(PAIRS, signs):
            q = s * m
            self.U[b] += q * self.x[a]
            corr = np.where(self.x[a] == L - 1, -q * L * self.x[b], 0)
            self.U[a] += corr
        self.U %= N

    # ---- update ------------------------------------------------------------------------
    def staples(self, mu):
        U, N = self.U, self.N
        out = []
        for nu in range(4):
            if nu == mu:
                continue
            Unu_xmu = sh(U[nu], mu)
            out.append(Unu_xmu - sh(U[mu], nu) - U[nu])                     # forward
            # backward plaquette at x - nu, reflected (w is even)
            Umu_m = sh(U[mu], nu, -1); Unu_m = sh(U[nu], nu, -1)
            out.append(-(Umu_m + sh(Unu_m, mu) - Unu_m))
        return np.stack(out) % N

    def sweep(self):
        N = self.N
        k = np.arange(N)[:, None, None]
        for mu in range(4):
            for p in (False, True):
                mask = self.par == p
                S = self.staples(mu)[:, mask]                       # (6, M)
                lg = self.w[(k + S[None]) % N].sum(1)               # (N, M)
                lg -= lg.max(0)
                c = np.cumsum(np.exp(lg), 0)
                r = self.rng.random(c.shape[1]) * c[-1]
                self.U[mu][mask] = (c < r).sum(0)

    # ---- measurements ------------------------------------------------------------------
    def plaq(self):
        U = self.U
        return np.stack([(U[a] + sh(U[b], a) - sh(U[a], b) - U[b]) % self.N for a, b in PAIRS])

    def line(self, mu, R):
        A = self.U[mu].copy()
        for i in range(1, R):
            A = A + sh(self.U[mu], mu, i)
        return A

    def wilson(self, R, T):
        tot, cnt = 0.0, 0
        th = 2 * np.pi / self.N
        for a in range(4):
            for b in range(4):
                if a == b or (R == T and b < a):
                    continue
                la, lb = self.line(a, R), self.line(b, T)
                n = la + sh(lb, a, R) - sh(la, b, T) - lb
                tot += np.cos(th * n).mean(); cnt += 1
        return tot / cnt

    def measure(self):
        n = self.plaq().reshape(6, -1)
        t = 2 * np.pi * n / self.N
        c1, c2, s1, s2 = np.cos(t).mean(1), np.cos(2 * t).mean(1), np.sin(t).mean(1), np.sin(2 * t).mean(1)
        f0 = (n == 0).mean()
        hist = np.bincount(n.ravel(), minlength=self.N) / n.size
        return np.concatenate([c1, c2, s1, s2, [f0, self.wilson(1, 1), self.wilson(1, 2), self.wilson(2, 2)], hist])


NAMES = [f"c1_{i}" for i in range(6)] + [f"c2_{i}" for i in range(6)] + [f"s1_{i}" for i in range(6)] + \
        [f"s2_{i}" for i in range(6)] + ["f0", "W11", "W12", "W22"]


def names(N):
    return NAMES + [f"h{k}" for k in range(N)]
