"""Free FitzHugh-Nagumo phase portrait and nullclines.

This script reproduces the *uncontrolled* (K = 0) FitzHugh-Nagumo phase
portrait used alongside the Pyragas-controlled results. The model parameters
match pyragas_fhn_control.py and validation/README.md.

Saved output: pyragas_free_phase_portrait.png

Run from the repository root:
    python fhn_phase_analysis.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar


# Match the parameters documented in pyragas_fhn_control.py.
A = 0.7
B = 0.8
TAU_FHN = 12.5
I_EXT = 0.5

# Requested plot palette.
DARK_RED = "#8B0000"  # former blue series: V-nullcline
BLACK = "#000000"     # former orange series: W-nullcline
DARK_PURPLE = "#4B0082"  # former green series: free-system limit cycle
GRID_GREY = "#D9D9D9"
TEXT_GREY = "#404040"


def free_fhn_rhs(_t: float, state: np.ndarray) -> tuple[float, float]:
    """Right-hand side of the free FHN model (Pyragas gain K = 0)."""
    v, w = state
    dv_dt = v - (v**3) / 3.0 - w + I_EXT
    dw_dt = (v + A - B * w) / TAU_FHN
    return dv_dt, dw_dt


def equilibrium() -> tuple[float, float]:
    """Find the free-system fixed point from the intersection of nullclines."""
    # From dv/dt = 0: w = v - v^3/3 + I_EXT.
    # From dw/dt = 0: w = (v + A)/B.
    def intersection(v: float) -> float:
        return v + A - B * (v - v**3 / 3.0 + I_EXT)

    root = root_scalar(intersection, bracket=(-2.0, 0.0), method="brentq")
    v_star = float(root.root)
    w_star = float((v_star + A) / B)
    return v_star, w_star


def upward_v_zero_crossing(_t: float, state: np.ndarray) -> float:
    """Event used to estimate the period from upward crossings of v = 0."""
    return float(state[0])


upward_v_zero_crossing.direction = 1
upward_v_zero_crossing.terminal = False


def simulate_free_limit_cycle(
    initial_state: tuple[float, float] = (1.0, 1.0),
    t_end: float = 600.0,
    transient_end: float = 250.0,
    sample_count: int = 6000,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrate the free system and return the late trajectory and period."""
    solution = solve_ivp(
        free_fhn_rhs,
        t_span=(0.0, t_end),
        y0=np.asarray(initial_state, dtype=float),
        method="Radau",
        rtol=1e-9,
        atol=1e-11,
        max_step=0.5,
        dense_output=True,
        events=upward_v_zero_crossing,
    )
    if not solution.success or solution.sol is None:
        raise RuntimeError(f"FHN integration failed: {solution.message}")

    crossings = solution.t_events[0]
    late_crossings = crossings[crossings >= transient_end]
    if len(late_crossings) < 3:
        raise RuntimeError(
            "Not enough late upward zero-crossings to estimate the period. "
            "Increase t_end or check the initial state."
        )

    # Use the last five available periods (or all available if fewer than six crossings).
    periods = np.diff(late_crossings)
    period_estimate = float(np.mean(periods[-5:]))

    t_plot = np.linspace(transient_end, t_end, sample_count)
    states = solution.sol(t_plot)
    return states[0], states[1], period_estimate


def make_phase_portrait(output_path: Path) -> dict[str, float]:
    """Create a simple, Excel-style phase portrait with the requested colours."""
    v_star, w_star = equilibrium()
    v_cycle, w_cycle, period = simulate_free_limit_cycle()

    # Jacobian of the free FHN system at the fixed point.
    jacobian = np.array(
        [[1.0 - v_star**2, -1.0], [1.0 / TAU_FHN, -B / TAU_FHN]],
        dtype=float,
    )
    eigenvalues = np.linalg.eigvals(jacobian)
    max_real_eigenvalue = float(np.max(eigenvalues.real))

    # Check that the computed fixed point lies on both nullclines.
    v_nullcline_residual = v_star - v_star**3 / 3.0 + I_EXT - w_star
    w_nullcline_residual = (v_star + A - B * w_star) / TAU_FHN
    if max(abs(v_nullcline_residual), abs(w_nullcline_residual)) > 1e-9:
        raise RuntimeError("Computed fixed point does not satisfy both nullclines.")

    v_axis = np.linspace(-2.2, 2.2, 1200)
    v_nullcline = v_axis - (v_axis**3) / 3.0 + I_EXT
    w_nullcline = (v_axis + A) / B

    fig, ax = plt.subplots(figsize=(8.2, 6.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # The plotted trajectory is the free-system limit cycle (K = 0).
    ax.plot(
        v_cycle,
        w_cycle,
        color=DARK_PURPLE,
        linewidth=1.9,
        label=r"Free-system limit cycle ($K=0$)",
        zorder=3,
    )
    ax.plot(
        v_axis,
        v_nullcline,
        color=DARK_RED,
        linewidth=2.0,
        label=r"V-nullcline ($\dot v=0$)",
        zorder=2,
    )
    ax.plot(
        v_axis,
        w_nullcline,
        color=BLACK,
        linewidth=1.8,
        label=r"W-nullcline ($\dot w=0$)",
        zorder=2,
    )
    ax.scatter(
        [v_star],
        [w_star],
        s=48,
        marker="o",
        facecolor=BLACK,
        edgecolor="white",
        linewidth=0.9,
        label="Unstable equilibrium",
        zorder=5,
    )

    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-0.55, 1.65)
    ax.set_xlabel("Membrane potential (v)", fontsize=11, color=TEXT_GREY)
    ax.set_ylabel("Recovery variable (w)", fontsize=11, color=TEXT_GREY)
    ax.set_title("Free FitzHugh–Nagumo Phase Portrait and Nullclines", fontsize=12, color=TEXT_GREY)
    ax.grid(True, color=GRID_GREY, linewidth=0.65)
    ax.tick_params(axis="both", colors=TEXT_GREY, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#BFBFBF")
        spine.set_linewidth(0.8)
    ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="#BFBFBF", fontsize=8.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "v_equilibrium": v_star,
        "w_equilibrium": w_star,
        "free_limit_cycle_period": period,
        "jacobian_eigenvalues": eigenvalues,
        "max_real_eigenvalue": max_real_eigenvalue,
        "v_nullcline_residual": float(v_nullcline_residual),
        "w_nullcline_residual": float(w_nullcline_residual),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("pyragas_free_phase_portrait.png"),
        help="Output PNG path (default: pyragas_free_phase_portrait.png)",
    )
    args = parser.parse_args()

    diagnostics = make_phase_portrait(args.output)
    print(f"Saved: {args.output}")
    print(
        "Free-system equilibrium: "
        f"(v0, w0) = ({diagnostics['v_equilibrium']:.6f}, "
        f"{diagnostics['w_equilibrium']:.6f})"
    )
    print(f"Estimated late limit-cycle period: {diagnostics['free_limit_cycle_period']:.5f}")
    eigenvalues = diagnostics["jacobian_eigenvalues"]
    print(
        "Jacobian eigenvalues at equilibrium: "
        + ", ".join(f"{value.real:+.6f}{value.imag:+.6f}j" for value in eigenvalues)
    )
    print(f"Largest eigenvalue real part: {diagnostics['max_real_eigenvalue']:+.6f}")
    print(
        "Nullcline residuals at equilibrium: "
        f"V-nullcline={diagnostics['v_nullcline_residual']:.2e}, "
        f"W-nullcline={diagnostics['w_nullcline_residual']:.2e}"
    )
    print("Model: K = 0 (uncontrolled FHN system)")
    print(f"Colours: V-nullcline={DARK_RED}, W-nullcline={BLACK}, limit cycle={DARK_PURPLE}")


if __name__ == "__main__":
    main()
