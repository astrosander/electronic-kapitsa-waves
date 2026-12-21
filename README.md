# Electronic Kapitsa waves

Simulations and analysis of flow instabilities, running waves, shocks and electron-electron relaxation rates in two-dimensional electron fluids.

| Folder | Contents |
| --- | --- |
| [`instability/`](instability/) | Drift-diffusion solver, drift-velocity sweeps, growth rates, wavelength selection |
| [`running_waves_vs_shocks/`](running_waves_vs_shocks/) | Classification of long-time states into running waves and shocks |
| [`relaxation_rates/`](relaxation_rates/) | Linearized collision integral and the decay rates of angular harmonics |
| [`hydraulic_jump/`](hydraulic_jump/) | Hydraulic-jump runs and phase diagram |
| [`dyakonov_shur/`](dyakonov_shur/) | Dyakonov-Shur instability |
| [`archive/`](archive/) | Early test scripts and animations |
| [`docs/`](docs/) | Numerical-methods text, slides, and the [old-to-new path table](docs/MOVED.md) |

## Start here

| Task | Script |
| --- | --- |
| Run the 1D solver | `instability/dn_vs_ud/main.py` (model, parameters and usage in its [README](instability/dn_vs_ud/README.md)) |
| Fast solver and parameter sweeps | `running_waves_vs_shocks/model.py`, `running_waves_vs_shocks/sweep.py` |
| Compute relaxation rates | `relaxation_rates/brute_force/` |

Run a script from its own folder: most read and write files relative to the current directory.

## Dependencies

Python 3 with `numpy`, `scipy` and `matplotlib`. Some scripts also need `numba`, `pandas`, `sympy` or `threadpoolctl`, and some figures need a LaTeX installation.

## Data not in the repository

Raw simulation output (`.npz`, `.pkl`, run folders) is excluded by `.gitignore`, apart from a few small files. Scripts containing an absolute `D:\` path expect such data; set the path to a local copy before running them.
