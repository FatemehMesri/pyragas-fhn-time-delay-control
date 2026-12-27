"""Adaptive-gain time-delayed feedback in the FitzHugh-Nagumo neuron.

dv/dt = v - v^3/3 - w + I + K(t) [v(t-tau) - v(t)]
dw/dt = (v + a - b w) / eps_inv
dK/dt = gamma [v(t-tau) - v(t)]^2,   K(0) = 0      (speed-gradient type law)

Fixed-step RK4; the delayed value uses cubic Hermite interpolation.
History: constant, equal to the initial state.
"""
import argparse
import numpy as np

A, B, TFHN, I = 0.7, 0.8, 12.5, 0.5


def fixed_point():
    r = np.roots([-1 / 3, 0.0, 1 - 1 / B, I - A / B])
    v = float(r[np.abs(r.imag) < 1e-10].real[0])
    return v, (v + A) / B


def simulate(y0, tau=6.0, gamma=0.1, K0=0.0, T=1500.0, dt=0.02):
    """y0 has shape (2, M): M trajectories integrated together."""
    y0 = np.atleast_2d(np.asarray(y0, float).T).T
    m = y0.shape[1]
    n, lag = int(round(T / dt)), int(round(tau / dt))
    assert abs(lag * dt - tau) < 1e-9, "tau must be a multiple of dt"
    Y = np.empty((n + 1, 3, m))
    dv = np.empty((n + 1, m))
    Y[0, :2], Y[0, 2] = y0, K0

    def rhs(y, vd):
        v, w, K = y
        e = vd - v
        return np.array([v - v**3 / 3 - w + I + K * e,
                         (v + A - B * w) / TFHN,
                         gamma * e**2])

    for i in range(n):
        j = i - lag
        if j < 0:
            d0 = dm = y0[0]
            d1 = y0[0] if j + 1 <= 0 else Y[j + 1, 0]
        else:
            d0, d1 = Y[j, 0], Y[j + 1, 0]
            dm = 0.5 * (d0 + d1) + dt / 8 * (dv[j] - dv[j + 1])
        k1 = rhs(Y[i], d0)
        dv[i] = k1[0]
        k2 = rhs(Y[i] + dt / 2 * k1, dm)
        k3 = rhs(Y[i] + dt / 2 * k2, dm)
        k4 = rhs(Y[i] + dt * k3, d1)
        Y[i + 1] = Y[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        dv[i + 1] = rhs(Y[i + 1], d1)[0]
    return np.arange(n + 1) * dt, Y


def success(Y, dt, tol=1e-3):
    """Null criterion: success only if |v - v*| < tol over the last 200 time units."""
    tail = Y[-int(200 / dt):, 0]
    return np.max(np.abs(tail - fixed_point()[0]), axis=0) < tol


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    y0 = rng.uniform([[-2.0], [-0.5]], [[2.0], [1.5]], size=(2, a.n))
    for name, kw in [("no control", dict(gamma=0.0, K0=0.0)),
                     ("fixed K=0.65", dict(gamma=0.0, K0=0.65)),
                     ("adaptive g=0.01", dict(gamma=0.01)),
                     ("adaptive g=0.1", dict(gamma=0.1)),
                     ("adaptive g=1", dict(gamma=1.0))]:
        for tau in (2.0, 6.0, 8.0):
            t, Y = simulate(y0, tau=tau, **kw)
            ok = success(Y, 0.02)
            K = Y[-1, 2]
            print(f"{name:16s} tau={tau:.0f} stabilised={ok.mean():.3f} "
                  f"final K median={np.median(K):.3f} max={K.max():.3f}")
    ends = [simulate([[1.0], [1.0]], tau=6.0, T=60.0, dt=h)[1][-1, :, 0]
            for h in (0.08, 0.04, 0.02, 0.01)]
    d = [np.abs(ends[i] - ends[i + 1]).max() for i in range(3)]
    print("step differences", d, "orders", [np.log2(d[i] / d[i + 1]) for i in range(2)])
