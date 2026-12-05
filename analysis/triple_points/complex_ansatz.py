import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
def Fc(x, N, b, g, d=4):
    hr, hi, kr, ki = x; n = np.arange(N); z = np.exp(2j*np.pi*n/N)
    a = hr*z.real + hi*z.imag + kr*(z**2).real + ki*(z**2).imag
    c = logsumexp(a); p = np.exp(a - c)
    t = p @ z; u = p @ z**2
    return d*(-c + hr*t.real + hi*t.imag + kr*u.real + ki*u.imag) - 0.5*d*(d-1)*(b*abs(t)**4 + g*abs(u)**4), t, u
def best(N, b, g, n=400, real=False, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        x0 = rng.uniform(-12, 12, 4)
        if real: x0[1] = x0[3] = 0
        f = lambda x: Fc(x if not real else [x[0], 0, x[1], 0], N, b, g)[0]
        r = minimize(f, x0[[0, 2]] if real else x0, method="BFGS", options=dict(gtol=1e-10))
        x = r.x if not real else np.array([r.x[0], 0, r.x[1], 0])
        out.append((r.fun, x))
    F, x = min(out, key=lambda q: q[0]); _, t, u = Fc(x, N, b, g)
    return F, x.round(4), np.round(t, 4), np.round(u, 4)
if __name__ == "__main__":
  for N, b, gs in [(7, 1.8, [-0.6, -0.5]), (5, 1.8, [-1.3, -1.2]), (9, 1.8, [-0.9, -0.6, -0.3])]:
    for g in gs:
        print(f"Z{N} b={b} g={g}\n  real : {best(N,b,g,real=True)}\n  cplx : {best(N,b,g)}")
