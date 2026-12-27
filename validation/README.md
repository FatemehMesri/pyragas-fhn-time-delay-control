# Validation of the Pyragas–FitzHugh–Nagumo results

Model (`pyragas_fhn_control.py`), parameters `a = 0.7, b = 0.8, tau_fhn = 12.5, I_ext = 0.5`:

```
dv/dt = v - v^3/3 - w + I_ext + K [ v(t - tau) - v(t) ]
dw/dt = (v + a - b w) / tau_fhn
```

Fixed point `(v0, w0) = (-0.8048, -0.1311)`, an unstable focus of the free neuron; the free limit
cycle has `T = 39.47`.

The results are checked on three independent levels. Run everything from the repository root.
`validation/dde_crosscheck.py` compares against the repository's own RK4 code and output, so
`pyragas_fhn_control.py` and `pyragas_fhn_simulation_data.csv` must be in the repository root
(checks 1 and 2 are skipped with a message if they are missing; the DOP853 check 3 always runs).

| Level | File | What it does |
|---|---|---|
| Analytical | `pyragas_bifurcation_analysis.py` | Hopf frequencies (closed-form quadratic in `omega^2`) and first-crossing delays `tau_1`, `tau_2` of the characteristic equation |
| Spectral | `validation/chebyshev_spectrum.py` | Chebyshev pseudo-spectral collocation of the linearised delay equation; leading eigenvalues |
| Time domain | `validation/dde_crosscheck.py` | Repository RK4 (`pyragas_fhn_control.py`) against SciPy DOP853 (method of steps, `rtol = 1e-10`) |

## 1. Analytical Hopf locus vs. spectrum

At the analytical band edges the leading collocation eigenvalue must lie on the imaginary axis with
`Im = ±omega`. For `K = 0.2, 0.3, 0.65, 1.0, 1.5` (both edges, `N = 60`) the largest `|Re λ|` is
`7e-14`. Inside the band `Re λ < 0` and just outside (±0.5 in `tau`) `Re λ > 0` for every `K` tested,
so `tau_1 < tau < tau_2` is the stabilising delay band.

| K | omega_- | tau_1 | omega_+ | tau_2 |
|---|---|---|---|---|
| 0.20 | 0.1858 | 8.98 | 0.3718 | 11.01 |
| 0.30 | 0.1590 | 7.24 | 0.4668 | 9.89 |
| 0.65 | 0.1308 | 4.53 | 0.6875 | 7.57 |
| 1.00 | 0.1215 | 3.33 | 0.8494 | 6.39 |
| 1.50 | 0.1155 | 2.43 | 1.0369 | 5.39 |

## 2. Spectral abscissa (K = 0.65)

Identical for `N = 20` and `N = 40` collocation nodes (to the 4 digits shown):

| tau | largest Re λ (Im λ) |
|---|---|
| 2 | +0.0412 (±0.1602) |
| 6 | −0.0128 (±0.1175) |
| 8 | +0.0056 (±0.6558) |

## 3. Time-domain cross-check

**RK4 output of the repository vs. DOP853** (`pyragas_fhn_simulation_data.csv`, `dt = 0.02`, start `(1, 1)`):

| | period | v range after t = 40 | max abs. difference to DOP853 on [0, 120] |
|---|---|---|---|
| free (K = 0) | 39.48 | [−1.970, 1.852] | 5.2e-07 |
| controlled (K = 0.65, tau = 2) | 49.58 | [−1.836, 1.613] | 5.0e-07 |

**Step-size study of the repository RK4 class** (max error of `v` on [0, 40], `K = 0.65`, `tau = 2`):

| dt | error | observed order |
|---|---|---|
| 0.16 | 1.1e-04 | - |
| 0.08 | 4.4e-07 | 7.95 |
| 0.04 | 2.6e-08 | 4.08 |
| 0.02 | 1.8e-09 | 3.83 |

The delayed state is read with cubic Hermite interpolation, giving about fourth-order convergence.
The jump between `dt = 0.16` and `0.08` is pre-asymptotic: `tau / dt = 12.5` is not an integer at
`dt = 0.16`, so the derivative breakpoints fall inside steps. Prefer `tau` to be a multiple of `dt`.

The committed CSV (check 1) was regenerated with the Hermite version and is rounded to six
decimals, so its difference from DOP853 is set by that rounding (below 1e-6). The `.xlsx` file
still holds the earlier linear-interpolation values.

**Long-time behaviour from (1, 1), K = 0.65** (DOP853, `t = 1500`):

| tau | late amplitude of v | period | verdict | prediction (Section 2) |
|---|---|---|---|---|
| 2 | 3.45 | 49.59 | oscillation | Re λ > 0 |
| 6 | 2.68 | 69.39 | oscillation | Re λ < 0 (locally stable) |
| 8 | 2.97 | 9.73 | oscillation | Re λ > 0 |

**Start close to the fixed point** (Table 3, "0.36 from equilibrium"; constant history equal to the
start): `tau = 2` and `tau = 8` oscillate for every offset tried. For `tau = 6` the trajectory
converges for the offsets `(dv, dw)` = `(0, +0.36)`, `(+0.36, +0.36)`, `(+0.255, +0.255)` and
`(−0.36, 0)`, but an offset of `+0.36` in `v` alone is already outside the basin and reaches the
limit cycle. State the direction of the offset when quoting this column.

For `tau = 6` the fixed point is linearly stable, yet a large perturbation such as `(1, 1)` still
ends on a limit cycle: the stability is local (a stable fixed point coexists with a stable limit
cycle).

## Notes

* `fhn_phase_analysis.py` integrates the *free* system with `solve_ivp` (Radau); DOP853 is used
  only in `validation/dde_crosscheck.py`.
