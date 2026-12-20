import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from typing import Tuple, Optional, List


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

        def get_state(t: float) -> np.ndarray:
            if t <= times[-1]:
                all_t = np.concatenate([hist_t, times])
                all_y = np.vstack([hist_y, states])

                sort_idx = np.argsort(all_t)
                t_sorted = all_t[sort_idx]
                y_sorted = all_y[sort_idx]

                _, unique_idx = np.unique(t_sorted, return_index=True)
                t_sorted = t_sorted[unique_idx]
                y_sorted = y_sorted[unique_idx]

                f_v = interp1d(t_sorted, y_sorted[:, 0], kind="linear", fill_value="extrapolate")
                f_w = interp1d(t_sorted, y_sorted[:, 1], kind="linear", fill_value="extrapolate")
                return np.array([f_v(t), f_w(t)])
            return states[-1]

        t = t_start
        while t < t_end:
            y_current = states[-1]
            t_curr = times[-1]

            v_del1 = get_state(t_curr - self.tau_delay)[0]
            k1_v, k1_w = self._derivatives(y_current[0], y_current[1], v_del1)
            k1 = np.array([k1_v, k1_w])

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
    save_path: Optional[str] = None,
) -> None:
    """Generates publication-quality comparative time series and phase portrait visualizations."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    axes[0].plot(t_uncontrolled, y_uncontrolled[:, 0], label="Uncontrolled ($K=0.0$)", color="crimson", alpha=0.85, linewidth=1.6)
    axes[0].plot(t_controlled, y_controlled[:, 0], label=f"Controlled ($K={K}$)", color="dodgerblue", alpha=0.9, linewidth=1.6)
    axes[0].set_title("Membrane Potential $v(t)$ Time Series", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Time ($t$)", fontsize=11)
    axes[0].set_ylabel("Membrane Potential ($v$)", fontsize=11)
    axes[0].legend(frameon=True, facecolor="white", fontsize=10)

    axes[1].plot(y_uncontrolled[:, 0], y_uncontrolled[:, 1], label="Uncontrolled Limit Cycle", color="crimson", alpha=0.75, linewidth=1.3)
    axes[1].plot(y_controlled[:, 0], y_controlled[:, 1], label=f"Controlled Trajectory ($K={K}$)", color="dodgerblue", alpha=0.9, linewidth=1.3)
    axes[1].set_title("Phase Space Trajectory Evolution $(v, w)$", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Membrane Potential ($v$)", fontsize=11)
    axes[1].set_ylabel("Recovery Variable ($w$)", fontsize=11)
    axes[1].legend(frameon=True, facecolor="white", fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    t_start, t_end, dt = 0.0, 120.0, 0.02
    initial_state = [1.0, 1.0]
    tau_d = 2.0
    feedback_gain = 0.65

    system_free = PyragasControlledFHN(K=0.0, tau_delay=tau_d)
    t_free, y_free = system_free.simulate(t_start, t_end, dt, initial_state)

    system_controlled = PyragasControlledFHN(K=feedback_gain, tau_delay=tau_d)
    t_ctrl, y_ctrl = system_controlled.simulate(t_start, t_end, dt, initial_state)

    plot_comparative_analysis(t_free, y_free, t_ctrl, y_ctrl, K=feedback_gain, save_path="pyragas_fhn_analysis.png")
