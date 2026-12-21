"""Fast summary for image 2 (reads only the stored diagnostics): python quick_summary.py RUNDIR > out.json"""
import os, sys, json
import numpy as np
rows = []
d = sys.argv[1]
for f in sorted(os.listdir(d)):
    if not f.endswith(".npz") or ".ckpt" in f or ".Nx" in f or ".tmp" in f:
        continue
    try:
        z = np.load(os.path.join(d, f), allow_pickle=True)
        r = z["run"].item(); t = z["diag_t"]; T = float(t[-1])
        last = t > T - max(250.0, 0.25 * T)
        gmax, gmin, rms = z["diag_gmax"], z["diag_gmin"], z["diag_nrms"]
        rows.append(dict(file=f, n0=r["n0"], u_d=r["u_d"], L=r["L"], Nx=r["Nx"], status=str(z["status"]), t_end=T,
                         gratio_last=float(np.mean(gmax[last] / gmin[last])), gratio_end=float(gmax[-1] / gmin[-1]),
                         rms0=float(rms[0]), rms_end=float(rms[-1]),
                         amp_rel=float((z["diag_nmax"][-1] - z["diag_nmin"][-1]) / r["n0"]),
                         npk_end=int(z["diag_npk"][-1]), npk_min=int(z["diag_npk"][last].min()), npk_max=int(z["diag_npk"][last].max()),
                         rms_relvar=float(np.ptp(rms[last]) / max(rms[last].mean(), 1e-300))))
    except Exception as e:
        print(f, e, file=sys.stderr)
json.dump(rows, sys.stdout)
