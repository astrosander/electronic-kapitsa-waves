"""
Spectral diagnostics for the running-waves vs shocks study:
follow the power spectrum P(k, t) = |n_k(t)|^2 of the density from the seeded uniform state to the
long-time state and read the regime off it.

  running waves: P locks onto spikes at the linearly selected k* and its harmonics m k*, whose
                 power falls off exponentially in m (smooth profile);
  shocks:        the power leaves k*: it spreads to large k (steepening; a jump has P ~ k^-2 up to
                 the inverse front width) and moves to small k (crests merge, the pattern coarsens
                 towards the box size).

Observables of one spectrum P_m = |n_m|^2, k_m = 2 pi m / L, m >= 1 (fluctuations only):
  k_p      dominant wavenumber (argmax P)
  k_e      energy centroid  sum k P / sum P
  k_g      gradient centroid sum k^3 P / sum k^2 P  (centroid of the spectrum of d_x n)
  R        = k_g / k_e: spectral steepness, 1 for a sinusoid, >> 1 when the gradient power sits at
           much smaller scales than the density power (sharp fronts)
  q2       P(2 k_p) / P(k_p): first-harmonic ratio (1/4 for a sawtooth, a^2/16-ish for weak waves)
  alpha    power-law exponent of the harmonic envelope P(m k_p) ~ m^-alpha over the harmonics above
           1e-6 of the peak (2 for a jump; large and growing with m for smooth waves)
  N_h      number of consecutive harmonics with P(m k_p) > 1e-6 P(k_p)

    python spectra.py summarize OUT [--procs N]   # OUT/runs/*.npz -> OUT/spec_summary.json, OUT/spec_series.npz
"""
import os, sys, json, argparse
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Model  # noqa: E402

H_THR = 1e-6


def linear_band(m: Model, n0, u, kmax=40.0, nk=8000):
    """k*, sigma*, and the edges of the unstable band (k_lo = 0 when long waves are unstable)."""
    k = np.linspace(kmax / nk, kmax, nk)
    s = m.growth(k, n0, u)
    i = int(np.argmax(s))
    if s[i] <= 0:
        return dict(k_star=np.nan, sigma_star=float(s[i]), k_lo=np.nan, k_hi=np.nan)
    pos = s > 0
    lo = i
    while lo > 0 and pos[lo - 1]:
        lo -= 1
    hi = i
    while hi < nk - 1 and pos[hi + 1]:
        hi += 1
    return dict(k_star=float(k[i]), sigma_star=float(s[i]), k_lo=0.0 if lo == 0 else float(k[lo]), k_hi=float(k[hi]))


def spec_obs(P, L):
    """Observables of one fluctuation spectrum P[m], m = 0..M (P[0], the mean, is ignored)."""
    P = np.asarray(P, dtype=float)[1:]
    m = np.arange(1, P.size + 1)
    k = 2 * np.pi * m / L
    E = P.sum()
    if not np.isfinite(E) or E <= 0:
        return dict(E=0.0, k_p=np.nan, k_e=np.nan, k_g=np.nan, R=np.nan, q2=np.nan, alpha=np.nan, N_h=0)
    ip = int(np.argmax(P)); mp_ = ip + 1
    k_e = (k * P).sum() / E
    k_g = (k**3 * P).sum() / (k**2 * P).sum()
    harm = []
    for j in range(1, P.size // mp_ + 1):
        r = P[j * mp_ - 1] / P[ip]
        if r < H_THR:
            break
        harm.append(r)
    harm = np.array(harm)
    q2 = float(P[2 * mp_ - 1] / P[ip]) if 2 * mp_ <= P.size else np.nan
    if harm.size >= 3:
        jj = np.arange(1, harm.size + 1)
        alpha = float(-np.polyfit(np.log(jj[1:]), np.log(harm[1:]), 1)[0])
    elif harm.size == 2:
        alpha = float(-np.log(harm[1]) / np.log(2))
    else:
        alpha = np.inf
    return dict(E=float(E), k_p=float(k[ip]), k_e=float(k_e), k_g=float(k_g), R=float(k_g / k_e),
                q2=q2, alpha=alpha, N_h=int(harm.size))


def frames_spectrum(frames):
    """Time-averaged |n_m|^2 of full-resolution frames (rows), m = 0..N/3."""
    F = np.asarray(frames, dtype=float)
    N = F.shape[1]
    return np.mean(np.abs(np.fft.rfft(F, axis=1) / N)**2, axis=0)[:N // 3]


SERIES = ["E", "k_p", "k_e", "k_g", "R"]


def analyze(path, series=False):
    z = np.load(path, allow_pickle=True)
    r = z["run"].item(); mdl = Model(**z["model"].item())
    L = r["L"]
    lin = linear_band(mdl, r["n0"], r["u_d"])
    out = dict(file=os.path.basename(path), study=os.path.basename(path).split("_")[0], status=str(z["status"]),
               t_end=float(z["t"]), **{k: r[k] for k in ("n0", "u_d", "L", "Nx", "seed")}, eps=r.get("eps", np.nan),
               mi_type=int(mdl.mi_type(r["n0"], r["u_d"])), u_c=float(mdl.u_c(r["n0"])), v2=float(mdl.v2(r["n0"])), **lin)
    fin = z["fin_n"]
    if len(fin):
        ob = spec_obs(frames_spectrum(fin), L)
        out.update({k + "_late": v for k, v in ob.items()})
        out["amp_rel"] = float((fin[-1].max() - fin[-1].min()) / r["n0"])
    ts = None
    if "spec_P" in z.files and len(z["spec_t"]):
        t = z["spec_t"]; P = z["spec_P"]
        obs = [spec_obs(p, L) for p in P]
        ts = {k: np.array([o[k] for o in obs], dtype=float) for k in SERIES}
        ts["t"] = t
        E = ts["E"]
        # saturation: first time the fluctuation power reaches half of its late value
        Elate = np.median(E[-max(3, len(E) // 10):])
        isat = int(np.argmax(E >= 0.5 * Elate)) if Elate > 0 else len(E) - 1
        out["t_sat"] = float(t[isat])
        out["E0"] = float(E[0]); out["E_late"] = float(Elate)
        # spectrum right at saturation vs late: does the power move away from k* after saturation?
        for k_ in ("k_p", "k_e", "k_g", "R"):
            out[k_ + "_sat"] = float(ts[k_][isat])
        # fraction of the power outside the linearly unstable band, at saturation and late
        k = 2 * np.pi * np.arange(P.shape[1]) / L
        if np.isfinite(lin["k_hi"]):
            above = k > lin["k_hi"]; below = (k > 0) & (k < lin["k_lo"])
            for tag, j in (("sat", isat), ("late", len(t) - 1)):
                Pj = P[j].astype(float); Ej = Pj[1:].sum()
                out["F_hi_" + tag] = float(Pj[above].sum() / Ej) if Ej > 0 else np.nan
                out["F_lo_" + tag] = float(Pj[below].sum() / Ej) if Ej > 0 else np.nan
    out = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in out.items()}
    return (out, ts) if series else out


def _one(path):
    try:
        return analyze(path, series=True)
    except Exception as e:  # noqa: BLE001
        print(path, repr(e), file=sys.stderr)
        return None


def summarize(out, procs):
    d = os.path.join(out, "runs")
    files = sorted(f for f in os.listdir(d)
                   if f.endswith(".npz") and ".ckpt" not in f and ".Nx" not in f and ".tmp" not in f)
    with mp.Pool(procs) as pool:
        res = pool.map(_one, [os.path.join(d, f) for f in files], chunksize=2)
    rows = [r for r, _ in filter(None, res)]
    with open(os.path.join(out, "spec_summary.json"), "w") as f:
        json.dump(rows, f)
    ser = {}
    for item in filter(None, res):
        row, ts = item
        if ts is not None:
            for k, v in ts.items():
                ser[row["file"][:-4] + "|" + k] = v.astype(np.float32)
    np.savez_compressed(os.path.join(out, "spec_series.npz"), **ser)
    print(f"{len(rows)} runs -> {out}/spec_summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["summarize"])
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    a = ap.parse_args()
    summarize(a.out, a.procs)
