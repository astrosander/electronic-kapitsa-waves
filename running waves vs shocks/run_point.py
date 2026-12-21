"""Run a single (n0, u_d) point: python run_point.py n0 u_d [L] [Nx] [seed] [t_max] [out]"""
import sys, os, time
import numpy as np
from model import Model, Run, simulate

n0, u_d = float(sys.argv[1]), float(sys.argv[2])
L = float(sys.argv[3]) if len(sys.argv) > 3 else 16 * np.pi
Nx = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
t_max = float(sys.argv[6]) if len(sys.argv) > 6 else 20000.0
out = sys.argv[7] if len(sys.argv) > 7 else f"runs/n{n0:.3f}_u{u_d:.3f}_L{L:.2f}_N{Nx}_s{seed}.npz"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
m = Model()
t0 = time.time()
st = simulate(m, Run(n0=n0, u_d=u_d, L=L, Nx=Nx, seed=seed, t_max=t_max), out, ckpt_every_wall=120,
              log=lambda s: print(f"[{os.path.basename(out)}] {s}", flush=True))
print(f"[{os.path.basename(out)}] status={st} wall={time.time()-t0:.0f}s  type={m.mi_type(n0, u_d)}", flush=True)
