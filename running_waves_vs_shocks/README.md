# Running waves and shocks

Long-time states of the unstable flow in the (n0, u_d) plane, compared with the linear theory (type I: running waves, type II: shocks).

| Script | Purpose |
| --- | --- |
| `model.py` | Solver; `check_vs_main.py` compares it with `instability/dn_vs_ud/main.py` |
| `run_point.py`, `sweep.py` | One run; parameter sweeps with a restartable work queue |
| `linear_theory.py` | Growth rates and linear phase diagram |
| `phase_diagrams.py`, `plot_results.py`, `plot_examples.py` | Phase diagrams and representative states |
| `spectra.py`, `spec_figs.py`, `spec_agree.py`, `fourier_coeffs.py` | Spectral diagnostics and their agreement with the linear type |
| `engaging/` | Slurm scripts |

Figures are in `figures/`. The `spec_summary.json`, `quick*.json` and `tasks.json` files hold the per-run results and parameters behind them. The raw runs (`runs/`), logs and locks are not in the repository; `tasks.json` defines the runs of each local sweep.
