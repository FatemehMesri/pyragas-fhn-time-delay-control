"""Cross-check of the time-domain results: repository RK4 vs SciPy DOP853.

DOP853 has no native delay support, so the delay equation is integrated with the
*method of steps*: on every interval [k tau, (k+1) tau] the delayed value
v(t - tau) is read from the dense output of the previous interval (constant
history (v, w) = initial state for t <= 0, the same history that
pyragas_fhn_control.py uses).

Checks performed
1. Repository output (pyragas_fhn_simulation_data.csv, RK4, dt = 0.02) against
   the DOP853 reference: period, amplitude and pointwise error.
2. Step-size study of the repository RK4 class (dt halved) against the reference.
3. Long-time behaviour of the controlled neuron started at (1, 1) for the three
   delays of Table 3 (tau = 2, 6, 8 at K = 0.65).

Run from the repository root:  python validation/dde_crosscheck.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:  # the repository RK4 class; checks 1-2 need it (check 1 also needs the CSV), check 3 does not
    from pyragas_fhn_control import PyragasControlledFHN  # noqa: E402
except ImportError:
    PyragasControlledFHN = None

A_, B_, TAU_FHN, I_EXT = 0.7, 0.8, 12.5, 0.5


def solve_dop853(K: float, tau: float, y0, t_end: float, rtol: float = 1e-10, atol: float = 1e-12):
    """Method of steps with DOP853. Returns a callable y(t) -> array of shape (2, len(t))."""
    y0 = np.asarray(y0, dtype=float)
    segments = []  # (t0, t1, dense solution)
    n_seg = int(np.ceil(t_end / tau - 1e-12))
    y_start = y0.copy()
    for k in range(n_seg):
        t0, t1 = k * tau, min((k + 1) * tau, t_end)
        prev = segments[-1][2] if segments else None

        def delayed_v(t: float, prev=prev) -> float:
            if prev is None:
                return y0[0]
            return float(prev.sol(t - tau)[0])

        def rhs(t, y, delayed_v=delayed_v):
            v, w = y
            return [
                v - v**3 / 3.0 - w + I_EXT + K * (delayed_v(t) - v),
                (v + A_ - B_ * w) / TAU_FHN,
            ]

        sol = solve_ivp(rhs, (t0, t1), y_start, method="DOP853", dense_output=True, rtol=rtol, atol=atol)
        segments.append((t0, t1, sol))
        y_start = sol.y[:, -1]

    def evaluate(t):
        t = np.asarray(t, dtype=float)
        out = np.empty((2, t.size))
        for t0, t1, sol in segments:
            m = (t >= t0 - 1e-12) & (t <= t1 + 1e-12)
            if m.any():
                out[:, m] = sol.sol(np.clip(t[m], t0, t1))
        return out

    return evaluate


def cycle_stats(t: np.ndarray, v: np.ndarray, t_min: float):
    """Period (mean peak-to-peak) and v range on t >= t_min."""
    pk, _ = find_peaks(v, prominence=0.5)
    pk = pk[t[pk] >= t_min]
    period = float(np.mean(np.diff(t[pk]))) if pk.size >= 2 else float("nan")
    m = t >= t_min
    return period, float(v[m].max()), float(v[m].min())


def check_repository_csv(csv_path: Path) -> None:
    print("1) Repository RK4 output vs DOP853 reference  (K = 0.65, tau = 2, start (1, 1))")
    df = pd.read_csv(csv_path)
    t = df["time"].to_numpy()
    ref = solve_dop853(0.65, 2.0, [1.0, 1.0], float(t[-1]))(t)
    for name, v_csv, v_ref in (
        ("uncontrolled (K=0)", df["v_uncontrolled"].to_numpy(), solve_dop853(0.0, 2.0, [1.0, 1.0], float(t[-1]))(t)[0]),
        ("controlled (K=0.65)", df["v_controlled"].to_numpy(), ref[0]),
    ):
        p1, hi1, lo1 = cycle_stats(t, v_csv, 40.0)
        p2, hi2, lo2 = cycle_stats(t, v_ref, 40.0)
        err = np.abs(v_csv - v_ref)
        print(f"   {name}")
        print(f"     RK4 (csv): T = {p1:6.2f}  v in [{lo1:+.3f}, {hi1:+.3f}]")
        print(f"     DOP853   : T = {p2:6.2f}  v in [{lo2:+.3f}, {hi2:+.3f}]")
        print(f"     max |v_RK4 - v_DOP853|: {err.max():.3e} on [0,120];  {err[t <= 40].max():.3e} on [0,40]")


def check_step_size(t_end: float = 40.0) -> None:
    """Max error of v over [0, t_end] for halved steps.

    The simulator advances with ``while t < t_end`` and accumulates ``t += dt``, so for
    some dt it ends one step *after* t_end. The error is therefore evaluated at the
    simulator's own time stamps, restricted to t <= t_end.
    """
    if PyragasControlledFHN is None:
        print("\n2) (skipped: pyragas_fhn_control.py not found in the repository root)")
        return
    print(f"\n2) Step-size study of the repository RK4 class (max |v - v_DOP853| on [0, {t_end:g}])")
    ref = solve_dop853(0.65, 2.0, [1.0, 1.0], t_end + 1.0)
    errs = []
    dts = [0.16, 0.08, 0.04, 0.02]
    for dt in dts:
        sys_c = PyragasControlledFHN(K=0.65, tau_delay=2.0)
        t_arr, y = sys_c.simulate(0.0, t_end, dt, [1.0, 1.0])
        m = t_arr <= t_end + 1e-9
        errs.append(float(np.max(np.abs(y[m, 0] - ref(t_arr[m])[0]))))
    print(f"   {'dt':>6} {'error':>12} {'observed order':>16}")
    for i, (dt, e) in enumerate(zip(dts, errs)):
        order = f"{np.log2(errs[i - 1] / e):16.2f}" if i else f"{'-':>16}"
        print(f"   {dt:6.2f} {e:12.3e} {order}")


def check_table3(K: float = 0.65, t_end: float = 1500.0) -> None:
    print(f"\n3) Long-time behaviour from (1, 1), K = {K}  (DOP853, t_end = {t_end:g})")
    print(f"   {'tau':>4}  {'late amplitude':>15}  {'period':>8}   verdict")
    for tau in (2.0, 6.0, 8.0):
        sol = solve_dop853(K, tau, [1.0, 1.0], t_end, rtol=1e-9, atol=1e-11)
        t = np.arange(0.0, t_end + 1e-9, 0.05)
        v = sol(t)[0]
        late = t >= 0.8 * t_end
        amp = float(v[late].max() - v[late].min())
        period, _, _ = cycle_stats(t, v, 0.6 * t_end)
        verdict = "oscillation" if amp > 1e-3 else "converges"
        print(f"   {tau:4.1f}  {amp:15.4f}  {period:8.2f}   {verdict}")


if __name__ == "__main__":
    csv = ROOT / "pyragas_fhn_simulation_data.csv"
    if csv.exists():
        check_repository_csv(csv)
    else:
        print(f"1) (skipped: {csv.name} not found in the repository root)")
    check_step_size()
    check_table3()
