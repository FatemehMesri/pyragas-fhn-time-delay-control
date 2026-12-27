# Adaptive-gain delayed feedback in the FitzHugh-Nagumo neuron

Question: can the law dK/dt = gamma (v(t-tau) - v(t))^2, K(0)=0, stabilise the fixed point
without tuning K by hand? (a=0.7, b=0.8, 1/eps=12.5, I=0.5; RK4, dt=0.02, T=1500.)

Success criterion: |v - v*| < 1e-3 over the last 200 time units.
200 random initial states (seed 2026), constant history.

Run: `python adaptive_pyragas_fhn.py` (NumPy only). Output: `results.txt`.

Result: success depends on both tau and gamma. A large gamma at tau=6 overshoots the
stabilising gain range and fails; no tested gamma succeeds at tau=8. This is therefore not
a parameter-free controller. Step-size check: observed order about 4 (tau=6, t=60).

Limitations: one parameter set, no noise, three delays and three gamma values.

Prepared December 2026 with AI assistance (Claude).
