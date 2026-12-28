import argparse
from pathlib import Path
from typing import Tuple, Optional, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class PyragasControlledFHN:
    """
    A production-grade implementation of the FitzHugh-Nagumo (FHN) neuronal model
    extended with Pyragas Time-Delay Feedback Control (TDFC).

    Governing Equations:
        dv/dt = v - (v^3)/3 - w + I_ext + K * [v(t - tau_delay) - v(t)]
        dw/dt = (v + a - b * w) / tau_fhn
    """

    def __init__(
        self,
        a: float = 0.7,
        b: float = 0.8,
        tau_fhn: float = 12.5,
        I_ext: float = 0.5,
        K: float = 0.0,
        tau_delay: float = 2.0,
    ) -> None:
        self.a = a
        self.b = b
        self.tau_fhn = tau_fhn
        self.I_ext = I_ext
        self.K = K
        self.tau_delay = tau_delay

    def _derivatives(self, v: float, w: float, v_delayed: float) -> Tuple[float, float]:
        """Calculates the right-hand side of the FHN system with Pyragas control."""
        dvdt = v - (v**3) / 3.0 - w + self.I_ext + self.K * (v_delayed - v)
        dwdt = (v + self.a - self.b * w) / self.tau_fhn
        return dvdt, dwdt

    def simulate(
        self,
        t_start: float,
        t_end: float,
        dt: float,
        y0: List[float],
        history_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulates the delay-coupled FHN system using a 4th-order Runge-Kutta (RK4)
        integration scheme combined with a history buffer interpolator.
        """
        times = [t_start]
        states = [np.array(y0, dtype=float)]

        if history_data is None:
            hist_t = np.linspace(t_start - self.tau_delay, t_start, 200)
            hist_y = np.tile(y0, (len(hist_t), 1))
        else:
            hist_t, hist_y = history_data

        if self.tau_delay < dt:
            raise ValueError("tau_delay must be at least one time step (dt).")
        derivs = []  # right-hand side at each stored time, used by the interpolant

        def get_state(t: float) -> np.ndarray:
            """Delayed state: given history for t <= t_start, cubic Hermite afterwards."""
            if t <= t_start:
                return np.array([np.interp(t, hist_t, hist_y[:, 0]),
                                 np.interp(t, hist_t, hist_y[:, 1])])
            i = int((t - t_start) / dt + 1e-9)
            if i >= len(times) - 1:
                return states[-1]
            h = times[i + 1] - times[i]
            x = (t - times[i]) / h
            return ((2 * x**3 - 3 * x**2 + 1) * states[i]
                    + (x**3 - 2 * x**2 + x) * h * derivs[i]
                    + (-2 * x**3 + 3 * x**2) * states[i + 1]
                    + (x**3 - x**2) * h * derivs[i + 1])

        t = t_start
        while t < t_end:
            y_current = states[-1]
            t_curr = times[-1]

            v_del1 = get_state(t_curr - self.tau_delay)[0]
            k1_v, k1_w = self._derivatives(y_current[0], y_current[1], v_del1)
            k1 = np.array([k1_v, k1_w])
            derivs.append(k1)

            y2 = y_current + 0.5 * dt * k1
            v_del2 = get_state((t_curr + 0.5 * dt) - self.tau_delay)[0]
            k2_v, k2_w = self._derivatives(y2[0], y2[1], v_del2)
            k2 = np.array([k2_v, k2_w])

            y3 = y_current + 0.5 * dt * k2
            v_del3 = get_state((t_curr + 0.5 * dt) - self.tau_delay)[0]
            k3_v, k3_w = self._derivatives(y3[0], y3[1], v_del3)
            k3 = np.array([k3_v, k3_w])

            y4 = y_current + dt * k3
            v_del4 = get_state((t_curr + dt) - self.tau_delay)[0]
            k4_v, k4_w = self._derivatives(y4[0], y4[1], v_del4)
            k4 = np.array([k4_v, k4_w])

            y_next = y_current + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t_next = t_curr + dt

            times.append(t_next)
            states.append(y_next)
            t = t_next

        return np.array(times), np.array(states)


def plot_comparative_analysis(
    t_uncontrolled: np.ndarray,
    y_uncontrolled: np.ndarray,
    t_controlled: np.ndarray,
    y_controlled: np.ndarray,
    K: float,
    tau_delay: float,
    save_path: Optional[str] = None,
    phase_save_path: Optional[str] = None,
) -> None:
    """Save separate, simple time-series and phase-space charts."""
    # The corresponding Excel charts use 0.8-unit spacing (every 40 rows at dt=0.02).
    # Sampling here affects plotting only; the simulation arrays remain unchanged.
    plot_slice = slice(None, None, 40)

    t_free_plot = t_uncontrolled[plot_slice]
    v_free_plot = y_uncontrolled[plot_slice, 0]
    t_controlled_plot = t_controlled[plot_slice]
    v_controlled_plot = y_controlled[plot_slice, 0]

    v_free_phase = y_uncontrolled[plot_slice, 0]
    w_free_phase = y_uncontrolled[plot_slice, 1]
    v_controlled_phase = y_controlled[plot_slice, 0]
    w_controlled_phase = y_controlled[plot_slice, 1]

    plt.style.use("default")

    def apply_excel_axes_style(ax) -> None:
        ax.set_facecolor("#FFFFFF")
        ax.grid(True, color="#D9D9D9", linewidth=0.8)
        ax.tick_params(colors="#404040")
        for spine in ax.spines.values():
            spine.set_color("#BFBFBF")

    # Chart 1: membrane potential versus time.
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.plot(
        t_free_plot,
        v_free_plot,
        label="Uncontrolled ($K=0.0$)",
        color="#8B0000",  # dark red: Excel blue series
        linewidth=1.8,
    )
    ax.plot(
        t_controlled_plot,
        v_controlled_plot,
        label=fr"Controlled ($K={K:.2f}, \tau={tau_delay:.1f}$)",
        color="#000000",  # black: Excel orange series
        linewidth=1.8,
    )
    ax.set_title("Membrane Potential $v(t)$ Time Series", fontsize=13)
    ax.set_xlabel("Time ($t$)", fontsize=11)
    ax.set_ylabel("Membrane Potential ($v$)", fontsize=11)
    apply_excel_axes_style(ax)
    ax.legend(frameon=True, facecolor="#FFFFFF", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.show()
    plt.close(fig)

    # Chart 2: trajectories in phase space.
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.plot(
        v_free_phase,
        w_free_phase,
        label="Uncontrolled Limit Cycle",
        color="#8B0000",  # dark red: Excel blue series
        linewidth=1.8,
    )
    ax.plot(
        v_controlled_phase,
        w_controlled_phase,
        label=fr"Controlled Trajectory ($K={K:.2f}, \tau={tau_delay:.1f}$)",
        color="#000000",  # black: Excel orange series
        linewidth=1.8,
    )
    ax.set_title("Phase Space Trajectories $(v, w)$", fontsize=13)
    ax.set_xlabel("Membrane Potential ($v$)", fontsize=11)
    ax.set_ylabel("Recovery Variable ($w$)", fontsize=11)
    apply_excel_axes_style(ax)
    ax.legend(frameon=True, facecolor="#FFFFFF", fontsize=10)
    fig.tight_layout()
    if phase_save_path:
        fig.savefig(phase_save_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.show()
    plt.close(fig)


def load_simulation_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the supplied simulation results without rerunning the DDE solver.

    The CSV must contain: time, v_uncontrolled, w_uncontrolled,
    v_controlled, and w_controlled.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Simulation CSV not found: {csv_path}")

    data = pd.read_csv(csv_path)
    required = [
        "time",
        "v_uncontrolled",
        "w_uncontrolled",
        "v_controlled",
        "w_controlled",
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            "Simulation CSV is missing required column(s): " + ", ".join(missing)
        )
    if data.empty:
        raise ValueError(f"Simulation CSV contains no rows: {csv_path}")

    time = data["time"].to_numpy(dtype=float)
    uncontrolled = data[["v_uncontrolled", "w_uncontrolled"]].to_numpy(dtype=float)
    controlled = data[["v_controlled", "w_controlled"]].to_numpy(dtype=float)
    if not (np.isfinite(time).all() and np.isfinite(uncontrolled).all() and np.isfinite(controlled).all()):
        raise ValueError("Simulation CSV contains non-finite values.")
    if len(time) < 2 or np.any(np.diff(time) <= 0):
        raise ValueError("The 'time' column must contain at least two strictly increasing values.")

    return time, uncontrolled, controlled


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate Pyragas-controlled FHN dynamics or plot existing CSV results."
    )
    parser.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Plot the existing simulation CSV instead of rerunning the model. "
            "Expected columns: time, v_uncontrolled, w_uncontrolled, "
            "v_controlled, w_controlled."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory for the generated PNG figures (default: current directory).",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=0.65,
        help="Feedback gain used for the controlled trajectory label and simulation (default: 0.65).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Feedback delay used for a fresh simulation (default: 2.0).",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.from_csv is not None:
        time, y_free, y_controlled = load_simulation_csv(args.from_csv)
        print(f"Loaded {len(time)} rows from: {args.from_csv}")
    else:
        # Preserve the original full-simulation pathway and its numerical settings.
        t_start, t_end, dt = 0.0, 120.0, 0.02
        initial_state = [1.0, 1.0]
        system_free = PyragasControlledFHN(K=0.0, tau_delay=args.delay)
        t_free, y_free = system_free.simulate(t_start, t_end, dt, initial_state)

        system_controlled = PyragasControlledFHN(K=args.gain, tau_delay=args.delay)
        time, y_controlled = system_controlled.simulate(
            t_start, t_end, dt, initial_state
        )
        if not np.allclose(t_free, time):
            raise RuntimeError("Free and controlled simulations returned different time grids.")
        time = t_free

    plot_comparative_analysis(
        time,
        y_free,
        time,
        y_controlled,
        K=args.gain,
        tau_delay=args.delay,
        save_path=str(args.output_dir / "pyragas_time_series.png"),
        phase_save_path=str(args.output_dir / "pyragas_phase_space.png"),
    )
    print(f"Saved: {args.output_dir / 'pyragas_time_series.png'}")
    print(f"Saved: {args.output_dir / 'pyragas_phase_space.png'}")


if __name__ == "__main__":
    main()
