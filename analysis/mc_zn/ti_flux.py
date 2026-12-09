"""Thermodynamic integration for the flux vs no-flux ("ice") branches of 4D Z_N gauge theory,
    S = - sum_p [beta cos theta_p + gamma cos 2 theta_p].

d lnZ / d beta = 6V <P1>,  d lnZ / d gamma = 6V <P2>  (P1, P2 = plaquette averages over the 6V
plaquettes; mc.ZN.plaq() returns all 6 planes at every site).

Branches / paths (ray = (beta, gamma) = lam * (2, -1), passes (4,-2) at lam=2 and (6,-3) at lam=3):
  ice : hot start at lam = 0 (lnZ = 4V lnN exactly), lam 0 -> LMAX -> 0.
  flux: uniform-flux start at lam = LMAX, lam LMAX -> 0 -> LMAX. Reference at LMAX:
        lnZ = 6V LMAX e0 + (V+3) ln N (+ ln 64 for the 2^6 sign patterns, optional), e0 = 2cos(2pi/N)-cos(4pi/N),
        excitations ~ exp(-2.5 LMAX) negligible.
  beta-legs at gamma=-3 from the lam=3 configuration of each branch: beta 6 -> 7 -> 6.
  flux7: flux start on the ray s*(7,-3) from s = SMAX down to 1 and back (independent reference for (7,-3)).

    python ti_flux.py JOB L        ->  raw_ti/<JOB>_L<L>.npz
"""
import sys, time, zlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mc import ZN

HERE = Path(__file__).resolve().parent
N = 8
LMAX, SMAX = 10.0, 3.0


def chain(z, path, nth, nme, keep=()):
    """Run along path [(beta, gamma)], return per-point measurement series and saved configs."""
    P = len(path)
    P1 = np.zeros((P, nme), np.float32); P2 = np.zeros_like(P1)
    S1 = np.zeros((P, nme, 6), np.float32)          # per-plane <sin theta>  (net flux, C-odd)
    H = np.zeros((P, N), np.float64)                # n_p histogram (point average)
    saved = {}
    th = 2 * np.pi / N
    for i, (b, g) in enumerate(path):
        z.set_coupling(b, g)
        for _ in range(nth):
            z.sweep()
        for m in range(nme):
            z.sweep()
            n = z.plaq().reshape(6, -1)
            t = th * n
            P1[i, m] = np.cos(t).mean(); P2[i, m] = np.cos(2 * t).mean()
            S1[i, m] = np.sin(t).mean(1)
            H[i] += np.bincount(n.ravel(), minlength=N)
        H[i] /= H[i].sum()
        for k in keep:
            if abs(b - k[0]) < 1e-9 and abs(g - k[1]) < 1e-9 and k not in saved:
                saved[k] = z.U.copy()
        if i % 20 == 0:
            print(f"  {i}/{P} b={b:.3f} g={g:.3f} P1={P1[i].mean():.4f} P2={P2[i].mean():.4f} "
                  f"|S1|max={np.abs(S1[i].mean(0)).max():.3f}", flush=True)
    return dict(P1=P1, P2=P2, S1=S1, H=H, path=np.array(path)), saved


def main(job, L):
    seed = zlib.crc32(f"{job}_{L}".encode())
    z = ZN(N, L, 0.0, 0.0, seed=seed)
    big = L >= 8
    dl = 0.05
    nth, nme = (100, 300) if big else (200, 1000)
    lam = np.round(np.arange(0, LMAX + 1e-9, dl), 4)
    if big:   # L=8: fine grid only up to lam=4; flux frozen above (integrand constant), ice stops at 4
        lam = np.round(np.r_[np.arange(0, 4.0 + 1e-9, dl), np.arange(4.25, LMAX + 1e-9, 0.25)], 4)
        lam_ice = lam[lam <= 4.0 + 1e-9]
    ray = lambda ls: [(2 * l, -l) for l in ls]
    out = {}
    K = (6.0, -3.0)
    if job in ("ice", "flux"):
        if job == "ice":
            li = lam_ice if big else lam
            z.hot(); legs = (li, li[::-1])
        else:
            z.flux(); legs = (lam[::-1], lam)
        r0, s0 = chain(z, ray(legs[0]), nth, nme, keep=[K])
        r1, _ = chain(z, ray(legs[1]), nth, nme)
        out.update({f"leg0_{k}": v for k, v in r0.items()})
        out.update({f"leg1_{k}": v for k, v in r1.items()})
        # beta-leg at gamma = -3 from the (6,-3) configuration of this branch
        z.U[:] = s0[K]
        bs = np.round(np.arange(6.0, 7.0 + 1e-9, 0.05), 4)
        r2, _ = chain(z, [(b, -3.0) for b in bs], nth, nme)
        r3, _ = chain(z, [(b, -3.0) for b in bs[::-1]], nth, nme)
        out.update({f"bleg0_{k}": v for k, v in r2.items()})
        out.update({f"bleg1_{k}": v for k, v in r3.items()})
    elif job == "flux7":
        z.flux()
        ss = np.round(np.arange(1.0, SMAX + 1e-9, 0.05 if big else 0.025), 4)
        r0, _ = chain(z, [(7 * s, -3 * s) for s in ss[::-1]], nth, nme)
        r1, _ = chain(z, [(7 * s, -3 * s) for s in ss], nth, nme)
        out.update({f"leg0_{k}": v for k, v in r0.items()})
        out.update({f"leg1_{k}": v for k, v in r1.items()})
    (HERE / "raw_ti").mkdir(exist_ok=True)
    np.savez(HERE / "raw_ti" / f"{job}_L{L}.npz", N=N, L=L, **out)


if __name__ == "__main__":
    t0 = time.time()
    main(sys.argv[1], int(sys.argv[2]))
    print(f"done {time.time() - t0:.0f}s")
