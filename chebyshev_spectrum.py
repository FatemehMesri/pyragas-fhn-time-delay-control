"""Chebyshev pseudo-spectral collocation check of the linear stability results.

The linearisation  x'(t) = A x(t) + B x(t - tau)  is the infinitesimal generator
problem  u'(theta) = lambda u(theta),  theta in [-tau, 0],  with the boundary
condition  u'(0) = A u(0) + B u(-tau).  Discretising u on Chebyshev nodes turns
it into a matrix eigenvalue problem whose rightmost eigenvalues approximate the
rightmost characteristic roots (Breda, Maset & Vermiglio).

Checks performed
1. spectral abscissa at K = 0.65 for tau = 2, 6, 8 (Table 3), for two grid sizes;
2. at the analytical band edges tau_1(K), tau_2(K) the leading eigenvalue lies
   on the imaginary axis with Im = +-omega (Table 1 vs the spectrum);
3. inside the band Re(lambda) < 0, just outside Re(lambda) > 0.

Run from the repository root:  python validation/chebyshev_spectrum.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pyragas_bifurcation_analysis import HopfBifurcationAnalyzer  # noqa: E402


def cheb(N: int):
    """Chebyshev differentiation matrix and nodes on [-1, 1] (Trefethen, cheb.m)."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2.0, np.ones(N - 1), 2.0]) * (-1.0) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    return D, x


def spectrum(analyzer: HopfBifurcationAnalyzer, K: float, tau: float, N: int = 40) -> np.ndarray:
    """Eigenvalues of the collocation matrix, sorted by decreasing real part."""
    A, B = analyzer.matrices(K)
    D, _ = cheb(N)  # node 0 is theta = 0, node N is theta = -tau
    Dtheta = D * (2.0 / tau)
    M = np.kron(Dtheta, np.eye(2))
    M[0:2, :] = 0.0  # the theta = 0 row carries the delay equation instead of u' = lambda u
    M[0:2, 0:2] += A
    M[0:2, 2 * N : 2 * N + 2] += B
    ev = np.linalg.eigvals(M)
    return ev[np.argsort(-ev.real)]


def leading(analyzer: HopfBifurcationAnalyzer, K: float, tau: float, N: int = 40) -> complex:
    ev = spectrum(analyzer, K, tau, N)
    return ev[0] if ev[0].imag >= 0 else ev[1]


def main() -> None:
    an = HopfBifurcationAnalyzer()
    print("1) Spectral abscissa at K = 0.65 (Table 3)")
    print(f"   {'tau':>4} {'N':>3}   leading eigenvalue")
    for tau in (2.0, 6.0, 8.0):
        for N in (20, 40):
            lam = leading(an, 0.65, tau, N)
            print(f"   {tau:4.1f} {N:3d}   {lam.real:+.4f} {lam.imag:+.4f}i")

    print("\n2) Eigenvalues at the analytical band edges (should be on the imaginary axis)")
    print(f"   {'K':>5} {'edge':>5} {'tau':>8} {'omega':>8}   Re(lambda)   Im(lambda)")
    worst = 0.0
    for K in (0.20, 0.30, 0.65, 1.00, 1.50):
        (w1, t1), (w2, t2) = an.hopf_points(K)
        for label, w, tau in (("tau_1", w1, t1), ("tau_2", w2, t2)):
            lam = leading(an, K, tau, 60)
            worst = max(worst, abs(lam.real))
            print(f"   {K:5.2f} {label:>5} {tau:8.4f} {w:8.4f}   {lam.real:+.2e}   {lam.imag:+.4f}")
    print(f"   max |Re(lambda)| at the edges: {worst:.1e}")

    print("\n3) Sign of the spectral abscissa across the band")
    print(f"   {'K':>5} {'tau_1-0.5':>10} {'mid':>10} {'tau_2+0.5':>10}   (Re of leading eigenvalue)")
    for K in (0.20, 0.30, 0.65, 1.00, 1.50):
        (w1, t1), (w2, t2) = an.hopf_points(K)
        vals = [leading(an, K, t, 60).real for t in (t1 - 0.5, 0.5 * (t1 + t2), t2 + 0.5)]
        print(f"   {K:5.2f} {vals[0]:+10.4f} {vals[1]:+10.4f} {vals[2]:+10.4f}")


if __name__ == "__main__":
    main()
