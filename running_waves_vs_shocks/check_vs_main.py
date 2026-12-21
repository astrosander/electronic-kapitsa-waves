"""
Cross-check of the ETDRK4 solver (model.py) against the repo's BDF solver `instability/dn_vs_ud/main.py`:
  1) the full right-hand sides agree to round-off for the same (n, p);
  2) trajectories from the same initial state agree (BDF, rtol=1e-4 as in main.py).
"""
import os, sys, time
import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "instability", "dn_vs_ud"))
sys.path.insert(0, HERE)
import main as M                      # noqa: E402  (repo solver)
from model import Model, Run, Solver  # noqa: E402

n0, u_d, L, Nx = 3.43, 3.03, 16 * np.pi, 256
mod = Model()
run = Run(n0=n0, u_d=u_d, L=L, Nx=Nx, eps=2e-2, seed=1)
S = Solver(mod, run)

M.par.U, M.par.Gamma0, M.par.w, M.par.Dn, M.par.Dp = mod.U, mod.gamma0, mod.w, mod.Dn, mod.Dp
M.par.nbar0, M.par.u_d, M.par.L, M.par.Nx = n0, u_d, L, Nx
M.par.seed_mode, M.par.lambda_diss, M.par.include_poisson = 2, 0.0, False
M.par.maintain_drift, M.par.n_floor = "field", run.n_floor
M._update_global_arrays()
E_base = M.E_base_from_drift(M.nbar_profile())
print(f"E: main.py {E_base:.12f}  model.py {S.E:.12f}")

vh0 = S.initial()
n_ = np.fft.irfft(vh0[0], Nx); p_ = np.fft.irfft(vh0[1], Nx)
y0 = np.concatenate([n_, p_])
d_main = M.rhs(0.0, y0, E_base)
dn, dp = S.rhs_physical(n_, p_)
print("max |rhs_main - rhs_etdrk4| / max|rhs| =",
      np.max(np.abs(d_main - np.concatenate([dn, dp]))) / np.max(np.abs(d_main)))

T = 150.0
t0 = time.time()
sol = solve_ivp(lambda t, y: M.rhs(t, y, E_base), (0, T), y0, t_eval=[T], method="BDF", rtol=1e-4, atol=1e-7)
tb = time.time() - t0
sol2 = solve_ivp(lambda t, y: M.rhs(t, y, E_base), (0, T), y0, t_eval=[T], method="BDF", rtol=1e-7, atol=1e-10)
t0 = time.time()
vh = vh0.copy(); t = 0.0
while t < T - 1e-9:
    vh, _ = S.advance(vh, 1.0, S.max_speed(vh)); t += 1.0
te = time.time() - t0
nb = sol.y[:Nx, -1]; nb2 = sol2.y[:Nx, -1]; ne = np.fft.irfft(vh[0], Nx)
amp = nb2.max() - nb2.min()
print(f"t={T}: amplitude {amp:.4f}")
print(f"  |n_BDF(rtol 1e-4) - n_BDF(rtol 1e-7)|_max / amp = {np.max(np.abs(nb - nb2)) / amp:.2e}")
print(f"  |n_ETDRK4 - n_BDF(rtol 1e-7)|_max / amp         = {np.max(np.abs(ne - nb2)) / amp:.2e}")
print(f"  wall: BDF(rtol 1e-4) {tb:.1f}s, ETDRK4 {te:.1f}s")
