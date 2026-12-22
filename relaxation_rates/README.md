# Relaxation rates of angular harmonics

| Folder | Contents |
| --- | --- |
| `brute_force/` | Most recent version in this repository: collision matrix on a square momentum lattice, rates for harmonics m = 1 to 20 |
| `earlier_versions/` | Previous implementations: nonlinear-mesh integrals (top level), first lattice version (`collision_integral_direct/`), eigenfunction studies (`new_m/`) |
| `current_relaxation_vs_density/` | `Gamma(n).py` -> `GammaJ_vs_n_BLG_PRB` |
| `eta_function_critical_velocity/` | `fig4.py` -> `fig4` |
| `restoring_density_scale/` | Description of the numerical method and of the density scale: `restoring_density_scale_v2.pdf`, its source `restoring_density_scale_v2_rebuilt.tex` (reconstructed from the PDF and the earlier draft), and the draft `numerical_procedure_with_dilute_section.tex` |

## `brute_force/` pipeline

1. `Iee_matrix_bruteforce_generate.py` writes one matrix per (mu, T) to `Matrixes_bruteforce/`.
2. `collect_gammas.py` solves the eigenproblem through `plot_ring.py` and writes `gammas_vs_mu.csv`.
3. `plot_gammas_vs_mu.py` plots `gammas_vs_mu` and `gammas_vs_mu_log_slope`.

This version covers sweeps over mu at fixed temperature. It predates a correction to the conversion from dimensionless to physical units (a factor of mu and a factor of (2 pi)^2), so it should not be used for absolute rates.
