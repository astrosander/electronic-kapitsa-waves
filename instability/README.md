# Instability of the uniform flow

| Folder | Contents | Main scripts and figures |
| --- | --- | --- |
| `dn_vs_ud/` | Density modulation and current versus drift velocity | `main.py` (solver, sweeps); `plot_from_data.py` -> `multiple_u_d/delta_n_vs_ud`, `final_profiles_panel*`; `plot_j_vs_ud_analysis.py` -> `j_vs_ud_Dn_half_rainbow`; `plot_diffusion_sweep_analysis.py` -> `j_vs_ud_diffusion_sweep` |
| `mass_injection/` | First time-dependent solver (its injection source term is switched off) and drift-velocity sweeps | `mass injection.py`, `parallel_running/main.py`; `plot_from_data.py` -> `multiple_u_d/`; `plot_mu_time_averaged.py` -> `out_drift/delta_n_vs_nu` |
| `linear_increment/` | Linear growth rate and critical drift velocity | `linear_instability_increment.py` -> `linear_instability_increment`; `phase_diagram_analytical.py` -> `blg_phase_diagram`; `critical u_d/` -> `u_star_parameters` |
| `wavelength_selection/` | Wavelength and dissipation of the selected mode | `dissipation_analysis.py` -> `W_vs_u_d`; `plot_from_npz_alternative.py` -> `figure3_panels`; `plot_from_npz.py` -> `snapshots_panels_m1to6` |
| `uc_gamma_est/` | Critical velocity estimated from resistivity data | `complete.py` -> `combined_rho_gamma_slopes_3x1`; `uc.py` -> `u_c_vs_x`; `lam.py` -> `lambda_star_vs_x` |
| `seed_mode_drift_velocity/` | Drift-velocity panels for seed modes 1 to 5 | |

Folder names inside `multiple_u_d/` and `out_drift/` record the run parameters.
