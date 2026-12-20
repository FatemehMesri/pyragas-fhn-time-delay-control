"""Hopf locus and stable-delay band of the Pyragas-controlled FitzHugh-Nagumo neuron.

Model (see pyragas_fhn_control.py):

    dv/dt = v - v^3/3 - w + I_ext + K [v(t - tau) - v(t)]
    dw/dt = (v + a - b w) / tau_fhn

Linearising about the fixed point (v0, w0) gives the characteristic equation

    lambda^2 - (a11 + a22) lambda + (a11 a22 - a12 a21) = K e^{-lambda tau} (lambda - a22),

with a11 = j11 - K (instantaneous part of the control), a12 = -1,
a21 = 1/tau_fhn and a22 = -b/tau_fhn.

Put lambda = i omega and write P(i w) = K Z(i w) e^{-i w tau}, Z = i w - a22:

* modulus:  |P(i w)|^2 = K^2 |Z(i w)|^2 is a quadratic in x = w^2, so the Hopf
  frequencies are obtained in closed form (no frequency scan, no tolerance);
* phase:    w * tau = arg Z - arg P  (mod 2 pi), the smallest positive solution is
  the first crossing of the imaginary axis.

For the parameters used in the project there are two Hopf frequencies,
omega_minus < omega_plus, giving tau_1 (lower edge) and tau_2 (upper edge) of the
band tau_1 < tau < tau_2 in which the fixed point is stabilised.

Change log w.r.t. the first version of this file
-------------------------------------------------
* The phase condition had the wrong sign of arg P (it used arg P + arg Z - pi),
  so tau_c was wrong (e.g. 1.30 instead of 4.53 / 7.57 at K = 0.65).
* Only one frequency was returned; both Hopf frequencies are now returned.
* The frequency scan with the tolerance |k_req - K| < 0.005 is replaced by the
  closed-form quadratic.
* Plot labels use raw strings (the old "\\tau" inside a normal string was
  rendered as a TAB followed by "au").
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import fsolve


class HopfBifurcationAnalyzer:
    """Linear stability and Hopf boundaries in the (K, tau_delay) plane."""

    def __init__(self, a: float = 0.7, b: float = 0.8, tau_fhn: float = 12.5, I_ext: float = 0.5):
        self.a = a
        self.b = b
        self.tau_fhn = tau_fhn
        self.I_ext = I_ext

        # Fixed point:  w = v - v^3/3 + I_ext  and  v + a - b w = 0.
        def eq(v: float) -> float:
            return v + self.a - self.b * (v - v**3 / 3.0 + self.I_ext)

        self.v0 = float(fsolve(eq, 0.0)[0])
        self.w0 = self.v0 - self.v0**3 / 3.0 + self.I_ext

        # Jacobian of the uncontrolled system at the fixed point.
        self.j11 = 1.0 - self.v0**2
        self.j12 = -1.0
        self.j21 = 1.0 / self.tau_fhn
        self.j22 = -self.b / self.tau_fhn

    # ------------------------------------------------------------------ #
    def matrices(self, K: float):
        """Return (A, B) of  x' = A x + B x(t - tau)  for gain K."""
        A = np.array([[self.j11 - K, self.j12], [self.j21, self.j22]])
        B = np.array([[K, 0.0], [0.0, 0.0]])
        return A, B

    def hopf_points(self, K: float):
        """All Hopf points for gain K as a list of (omega, tau_first_crossing)."""
        a11, a12, a21, a22 = self.j11 - K, self.j12, self.j21, self.j22
        s = a11 + a22
        c = a11 * a22 - a12 * a21
        # |P|^2 - K^2 |Z|^2 = x^2 + (s^2 - 2c - K^2) x + (c^2 - K^2 a22^2),  x = omega^2
        coeff = [1.0, s**2 - 2.0 * c - K**2, c**2 - (K * a22) ** 2]
        out = []
        for x in np.roots(coeff):
            if abs(x.imag) > 1e-12 or x.real <= 0.0:
                continue
            w = float(np.sqrt(x.real))
            P = (-(w**2) + c) - 1j * s * w
            Z = 1j * w - a22
            phase = (np.angle(Z) - np.angle(P)) % (2.0 * np.pi)
            out.append((w, phase / w))
        return sorted(out)

    def compute_hopf_band(self, K_range: np.ndarray) -> pd.DataFrame:
        """omega_minus, tau_1, omega_plus, tau_2 for every K that has two Hopf points."""
        rows = []
        for K in K_range:
            pts = self.hopf_points(float(K))
            if len(pts) == 2:
                (w1, t1), (w2, t2) = pts
                rows.append(
                    {
                        "K": float(K),
                        "omega_minus": w1,
                        "tau_1": t1,
                        "omega_plus": w2,
                        "tau_2": t2,
                        "band_width": t2 - t1,
                    }
                )
        return pd.DataFrame(rows)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    analyzer = HopfBifurcationAnalyzer()
    print(f"Fixed point: v0 = {analyzer.v0:.6f}, w0 = {analyzer.w0:.6f}")

    K_table = np.array([0.20, 0.30, 0.65, 1.00, 1.50])
    print(analyzer.compute_hopf_band(K_table).round(4).to_string(index=False))

    K_vals = np.linspace(0.14, 1.5, 300)
    df_band = analyzer.compute_hopf_band(K_vals)
    df_band.to_csv("hopf_band_data.csv", index=False)

    # Keep all computed values in the CSV; reduce plotted markers to match the simple Excel chart.
    plot_band = df_band.iloc[::4].copy()

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.fill_between(
        plot_band["K"],
        plot_band["tau_1"],
        plot_band["tau_2"],
        color="#4B0082",  # dark purple: stable-delay band
        alpha=0.15,
        label="Stable delay band",
    )
    ax.plot(
        plot_band["K"],
        plot_band["tau_1"],
        color="#8B0000",  # dark red: lower Hopf boundary (Excel blue series)
        linewidth=2.0,
        label=r"$\tau_1(K)$ (lower edge)",
    )
    ax.plot(
        plot_band["K"],
        plot_band["tau_2"],
        color="#000000",  # black: upper Hopf boundary (Excel orange series)
        linewidth=2.0,
        label=r"$\tau_2(K)$ (upper edge)",
    )
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, color="#D9D9D9", linewidth=0.8)
    ax.tick_params(colors="#404040")
    for spine in ax.spines.values():
        spine.set_color("#BFBFBF")
    ax.set_title(r"Hopf boundaries in $(K, \tau)$ parameter space", fontsize=13)
    ax.set_xlabel(r"Feedback gain $K$", fontsize=11)
    ax.set_ylabel(r"Delay $\tau$", fontsize=11)
    ax.legend(frameon=True, facecolor="#FFFFFF", fontsize=10)
    fig.tight_layout()
    fig.savefig("pyragas_hopf_bifurcation.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.show()
    plt.close(fig)
