"""
Phase-diagram sweep for the running-waves vs shocks study, built for the MIT Engaging
`mit_preemptable` partition (jobs can be preempted and requeued at any time).

    python sweep.py make OUT                 # write OUT/tasks.json
    python sweep.py work OUT --procs 32      # worker pool; run inside every SLURM job
    python sweep.py summarize OUT --procs 32 # final-state metrics of all runs -> OUT/summary.json

Work queue: a task is claimed by mkdir(OUT/locks/<id>) (atomic on NFS); its checkpoint is refreshed
every few minutes, and a claim whose checkpoint/heartbeat is older than STALE seconds (preempted job)
is taken over by any idle worker, which resumes from the checkpoint.  A run that blows up is repeated
with Nx doubled (shock not resolved) up to NX_MAX.
"""
import os, sys, json, time, socket, argparse, traceback
import numpy as np
import multiprocessing as mp
from dataclasses import asdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Model, Run, simulate, count_peaks  # noqa: E402

STALE = float(os.environ.get("STALE", "1800"))
NX_MAX = int(os.environ.get("NX_MAX", "8192"))
L0 = 16 * np.pi


def _task(study, mdl, n0, u, L=L0, Nx=1024, seed=0, **kw):
    tid = (f"{study}_Dn{mdl.Dn:g}_Dp{mdl.Dp:g}_n{n0:.3f}_u{u:.3f}_L{L:.2f}_s{seed}")
    return dict(id=tid, study=study, model=asdict(mdl),
                run=dict(n0=round(n0, 6), u_d=round(u, 6), L=L, Nx=Nx, seed=seed, **kw))


def make_fast_tasks():
    """Coarse grid for a quick phase diagram: 1% seed, early steady test, 8 min wall cap per run."""
    m = Model()
    tasks = []
    for n0 in np.arange(1.0, 6.0 + 1e-9, 0.2):
        uc = m.u_c(n0)
        for u in np.arange(2.0, 4.6 + 1e-9, 0.1):
            if u < uc - 0.2:
                continue
            s_star = m.sigma_max(n0, u, kmax=40, nk=8000)[0]
            t_min = float(np.clip(15 / s_star, 600, 3000)) if s_star > 0 else 600.0
            tasks.append(_task("fast", m, n0, u, eps=1e-2, t_min=t_min, t_max=5000.0, steady_w=250.0,
                               wall_max=480.0))
    return tasks


def make_spec_quick_tasks():
    """Quick version of make_spec_tasks (one round on ~900 CPUs, <~10 min): the three cuts with dense
    spectrograms plus a coarse L = 16 pi grid, t <= 3000, 6 min wall cap per run."""
    m = Model()
    common = dict(eps=1e-3, t_max=3000.0, t_min=1000.0, steady_w=300.0, wall_max=360.0)
    tasks = []
    cuts = [(2.0, u) for u in np.arange(2.7, 4.8 + 1e-9, 0.1)] + [(4.5, u) for u in np.arange(2.3, 4.6 + 1e-9, 0.1)] \
        + [(n, 3.4) for n in np.arange(1.0, 6.0 + 1e-9, 0.25)]
    for n0, u in sorted({(round(a, 3), round(b, 3)) for a, b in cuts}):
        tasks.append(_task("qCut", m, n0, u, **common, dt_spec=1.0, t_spec_switch=3000.0))
    for n0 in np.arange(1.0, 6.0 + 1e-9, 0.2):
        uc = m.u_c(n0)
        for u in np.arange(2.0, 4.8 + 1e-9, 0.1):
            if u >= uc - 0.1:
                tasks.append(_task("q", m, n0, u, **common))
    return tasks


def make_spec_tasks():
    """Spectral study: small seed, full-resolution |n_k(t)|^2 recorded along the whole run.
    Ordered most expensive first (run with ORDERED=1) so that the long runs do not form the tail."""
    m = Model()
    common = dict(eps=1e-3, t_max=6000.0, steady_w=500.0, wall_max=1500.0)
    tasks = []
    def add(study, n0, u, **kw):
        s_star = m.sigma_max(n0, u, kmax=40, nk=8000)[0]
        t_min = float(np.clip(15 / s_star, 1000, 3000)) if s_star > 0 else 1000.0
        tasks.append(_task(study, m, n0, u, **{**common, "t_min": t_min, **kw}))
    # 1) box-size dependence (coarsening is limited by the box), coarse grid
    for L, Nx in [(32 * np.pi, 2048), (8 * np.pi, 512)]:
        for n0 in np.arange(1.0, 6.0 + 1e-9, 0.25):
            uc = m.u_c(n0)
            for u in np.arange(2.0, 4.8 + 1e-9, 0.1):
                if u >= uc - 0.1:
                    add("specL", n0, u, L=L, Nx=Nx)
    # 2) dense-in-time spectrograms along three cuts through the phase diagram
    cuts = [(2.0, u) for u in np.arange(2.7, 4.8 + 1e-9, 0.1)] + [(4.5, u) for u in np.arange(2.3, 4.6 + 1e-9, 0.1)] \
        + [(n, 3.4) for n in np.arange(1.0, 6.0 + 1e-9, 0.25)]
    for n0, u in sorted({(round(a, 3), round(b, 3)) for a, b in cuts}):
        add("specCut", n0, u, dt_spec=1.0, t_spec_switch=4000.0)
    # 3) main phase diagram, L = 16 pi
    for n0 in np.arange(0.8, 6.2 + 1e-9, 0.1):
        uc = m.u_c(n0)
        for u in np.arange(1.9, 5.0 + 1e-9, 0.05):
            if u >= uc - 0.15:
                add("spec", n0, u)
    # 4) two more random seeds on a coarser grid
    for s in (1, 2):
        for n0 in np.arange(1.0, 6.0 + 1e-9, 0.2):
            uc = m.u_c(n0)
            for u in np.arange(2.0, 4.8 + 1e-9, 0.1):
                if u >= uc - 0.1:
                    add("specSeed", n0, u, seed=s)
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))
    return tasks


def make_tasks():
    m = Model()
    tasks = []
    # 1) main phase diagram, fixed box L = 16 pi
    u_grid = np.concatenate([np.arange(2.0, 4.0 + 1e-9, 0.05), np.arange(4.1, 5.0 + 1e-9, 0.1)])
    for n0 in np.arange(1.0, 6.0 + 1e-9, 0.1):
        uc = m.u_c(n0)
        for u in u_grid:
            if u < uc - 0.3:
                continue
            tasks.append(_task("main", m, n0, u))
    # 2) second random seed on a coarser grid
    for n0 in np.arange(1.0, 6.0 + 1e-9, 0.2):
        uc = m.u_c(n0)
        for u in np.arange(2.0, 5.0 + 1e-9, 0.1):
            if u >= uc - 0.1:
                tasks.append(_task("seed", m, n0, u, seed=1))
    # 3) box-size dependence along cuts through the type I / type II boundary
    for n0 in [2.0, 2.5, 3.0, 3.2, 3.29, 3.4, 3.6, 4.0, 5.0]:
        uc = m.u_c(n0)
        for du in [0.03, 0.1, 0.2, 0.4, 0.8]:
            for L, Nx in [(4 * np.pi, 256), (8 * np.pi, 512), (32 * np.pi, 2048), (64 * np.pi, 4096)]:
                tasks.append(_task("L", m, n0, uc + du, L=L, Nx=Nx))
    # 4) the two setups of Fig. 2 of the notes (L = 2 pi M / k*), three seeds each
    for (n0, u, L, Nx) in [(3.0, 3.1, 2 * np.pi * 5 / m.sigma_max(3.0, 3.1)[1], 512),
                           (3.43, 3.03, 2 * np.pi * 6 / m.sigma_max(3.43, 3.03)[1], 1024)]:
        for s in range(3):
            tasks.append(_task("notes", m, n0, u, L=L, Nx=Nx, seed=s))
    # 5) equal diffusivities (Dn = Dp): linear theory has no type I at all
    for mm in [Model(Dn=0.5, Dp=0.5), Model(Dn=0.1, Dp=0.1)]:
        for n0 in [1.0, 2.0, 3.0, 4.0, 5.0]:
            uc = mm.u_c(n0)
            for du in [0.03, 0.1, 0.3, 0.6, 1.0]:
                tasks.append(_task("DnDp", mm, n0, uc + du))
    # 6) fine scan just above onset: supercritical (amplitude -> 0) or subcritical (jump)?
    for n0 in [2.0, 2.5, 3.0, 3.6, 4.0, 5.0]:
        uc = m.u_c(n0)
        for du in [0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32]:
            s_star = m.sigma_max(n0, uc + du, kmax=40, nk=20000)[0]
            if s_star <= 0 or 50 / s_star > 150000:
                continue
            tasks.append(_task("onset", m, n0, uc + du, t_max=float(np.clip(50 / s_star, 30000, 150000))))
    # do not let the steady-state test act before ~15 linear e-folding times
    for t in tasks:
        r = t["run"]
        s_star = Model(**t["model"]).sigma_max(r["n0"], r["u_d"], kmax=40, nk=8000)[0]
        t_max = r.get("t_max", Run.t_max)
        r["t_min"] = float(np.clip(15 / s_star, Run.t_min, 0.5 * t_max)) if s_star > 0 else Run.t_min
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))
    return tasks


# ---------------- queue ----------------
def paths(out, tid):
    return (os.path.join(out, "runs", tid + ".npz"), os.path.join(out, "locks", tid),
            os.path.join(out, "logs", tid + ".log"))


def _me():
    return [socket.gethostname(), os.environ.get("SLURM_JOB_ID", "-"),
            os.environ.get("SLURM_RESTART_COUNT", "0"), str(os.getpid())]


def try_claim(out, tid):
    res, lock, _ = paths(out, tid)
    if os.path.exists(res):
        return False
    try:
        os.mkdir(lock)
    except FileExistsError:
        hb = os.path.join(lock, "hb")
        ck = res + ".ckpt.npz"
        try:
            owner = open(hb).read().split()
            last = max([os.path.getmtime(p) for p in (hb, ck, lock) if os.path.exists(p)])
        except (OSError, ValueError):
            return False
        me = _me()
        requeued_self = (len(owner) >= 3 and owner[1] == me[1] != "-" and int(owner[2]) < int(me[2]))
        dead_local = len(owner) >= 4 and owner[0] == me[0] and not os.path.exists(f"/proc/{owner[3]}")
        if time.time() - last < STALE and not requeued_self and not dead_local:
            return False
        try:                                    # take over a stale claim atomically
            os.rename(lock, lock + f".stale.{socket.gethostname()}.{os.getpid()}.{time.time():.0f}")
            os.mkdir(lock)
        except OSError:
            return False
    with open(os.path.join(lock, "hb"), "w") as f:
        f.write(" ".join(_me()) + "\n")
    return True


def run_task(out, task):
    res, lock, logf = paths(out, task["id"])
    hb = os.path.join(lock, "hb")
    mdl = Model(**task["model"])
    r = dict(task["run"])
    with open(logf, "a") as lf:
        def log(s):
            lf.write(f"{time.strftime('%H:%M:%S')} {s}\n"); lf.flush()
            os.utime(hb)
        while True:
            log(f"start Nx={r['Nx']} on {socket.gethostname()} job {os.environ.get('SLURM_JOB_ID', '-')}")
            t0 = time.time()
            tmp = res.replace(".npz", f".Nx{r['Nx']}.npz")
            st = simulate(mdl, Run(**r), tmp, ckpt_every_wall=float(os.environ.get("CKPT_WALL", "300")), log=log)
            log(f"status={st} wall={time.time() - t0:.0f}s")
            if st == "blowup" and r["Nx"] < NX_MAX:
                os.replace(tmp, tmp.replace(".npz", ".blowup.npz"))
                r["Nx"] *= 2
                continue
            os.replace(tmp, res)
            return st


def worker(out, tasks, wid):
    np.random.seed((os.getpid() * 7919 + wid) % 2**32)
    order = np.arange(len(tasks)) if os.environ.get("ORDERED") else np.random.permutation(len(tasks))
    done_any = True
    while done_any:
        done_any = False
        for i in order:
            t = tasks[i]
            if try_claim(out, t["id"]):
                try:
                    run_task(out, t)
                except Exception:
                    with open(paths(out, t["id"])[2], "a") as lf:
                        lf.write(traceback.format_exc())
                done_any = True


# ---------------- summary ----------------
def front_metrics(n, L):
    """Steepness S = max|dn/dx| * lambda / (pi * amp) (= 1 for a sinusoid), lambda = L / #crests,
    and the front width ell = amp / max|dn/dx| in units of lambda."""
    N = n.size
    k = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
    dn = np.fft.irfft(1j * k * np.fft.rfft(n), N)
    amp = n.max() - n.min()
    npk = max(count_peaks(n), 1)
    lam = L / npk
    g = np.abs(dn).max()
    asym = max(dn.max(), -dn.min()) / max(min(dn.max(), -dn.min()), 1e-300)
    return dict(amp=amp, npk=npk, S=g * lam / (np.pi * amp) if amp > 0 else 0.0,
                ell_over_lam=amp / g / lam if g > 0 else np.inf, asym=asym)


def _best_shift(a, b, L):
    N = a.size
    A = np.fft.rfft(a - a.mean()); B = np.fft.rfft(b - b.mean())
    xc = np.fft.irfft(np.conj(A) * B, 16 * N)             # zero-padded cross-correlation
    s = np.argmax(xc) * L / (16 * N)
    return (s + L / 2) % L - L / 2, A, B


def traveling_wave_residual(fn, L):
    """Mismatch between consecutive final frames after the best rigid shift
    (0 for an exact traveling wave n(x - c t))."""
    N = fn.shape[1]
    k = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
    res = []
    for a, b in zip(fn[:-1], fn[1:]):
        s, A, B = _best_shift(a, b, L)
        res.append(np.linalg.norm(A * np.exp(-1j * k * s) - B) / max(np.linalg.norm(B), 1e-300))
    return float(np.median(res)) if res else np.nan


def pattern_speed(mdl, r, vh, dt=0.05):
    from model import Solver
    S = Solver(Model(**mdl), Run(**{k: r[k] for k in ("n0", "u_d", "L", "Nx", "seed")}))
    vh2, _ = S.advance(vh.copy(), dt, S.max_speed(vh))
    a = np.fft.irfft(vh[0], r["Nx"]); b = np.fft.irfft(vh2[0], r["Nx"])
    return _best_shift(a, b, r["L"])[0] / dt


def summarize_one(path):
    z = np.load(path, allow_pickle=True)
    r = z["run"].item(); mdl = z["model"].item()
    t = z["diag_t"]; rms = z["diag_nrms"]; npk = z["diag_npk"]
    T = float(t[-1]); W = max(500.0, 0.25 * T)
    last = t > T - W
    fn = z["fin_n"].astype(float); ft = z["fin_t"]
    fm = [front_metrics(f, r["L"]) for f in fn[-10:]]
    twres = traveling_wave_residual(fn[-20:], r["L"]) if len(ft) > 2 else np.nan
    c = pattern_speed(mdl, r, z["vh"]) if str(z["status"]) != "blowup" else np.nan
    m = Model(**mdl)
    s_star, k_star = m.sigma_max(r["n0"], r["u_d"], kmax=40, nk=8000)
    # time at which the crest number last changed and when rms first reached 90% of final
    ch = np.where(np.diff(npk) != 0)[0]
    t_last_change = float(t[ch[-1] + 1]) if ch.size else 0.0
    i90 = np.argmax(rms >= 0.9 * rms[last].mean()) if rms[last].mean() > 0 else 0
    return dict(
        file=os.path.basename(path), status=str(z["status"]), t_end=T, **{k: r[k] for k in ("n0", "u_d", "L", "Nx", "seed")},
        Dn=mdl["Dn"], Dp=mdl["Dp"], mi_type=int(m.mi_type(r["n0"], r["u_d"])), c2=float(m.c2(r["n0"], r["u_d"])),
        sigma_star=float(s_star), k_star=float(k_star), u_c=float(m.u_c(r["n0"])), v2=float(m.v2(r["n0"])),
        rms0=float(rms[0]), rms_end=float(rms[-1]), rms_last_mean=float(rms[last].mean()),
        rms_last_relvar=float((rms[last].max() - rms[last].min()) / max(rms[last].mean(), 1e-300)),
        npk_end=int(npk[-1]), npk_last_min=int(npk[last].min()), npk_last_max=int(npk[last].max()),
        mdom_end=int(z["diag_mdom"][-1]), t_last_npk_change=t_last_change, t_sat=float(t[i90]),
        amp_rel=float(np.mean([f["amp"] for f in fm]) / r["n0"]), S=float(np.mean([f["S"] for f in fm])),
        ell_over_lam=float(np.mean([f["ell_over_lam"] for f in fm])), asym=float(np.mean([f["asym"] for f in fm])),
        nmin_rel=float(z["diag_nmin"][-1] / r["n0"]), nmax_rel=float(z["diag_nmax"][-1] / r["n0"]),
        gratio_end=float(z["diag_gmax"][-1] / z["diag_gmin"][-1]) if z["diag_gmin"][-1] != 0 else np.nan,
        gratio_last=float(np.mean(z["diag_gmax"][last] / np.where(z["diag_gmin"][last] != 0, z["diag_gmin"][last], np.nan))),
        J_end=float(z["diag_J"][-1]), J0=r["n0"] * r["u_d"], c_pattern=c, tw_residual=twres,
        wall=float(z["wall"]))


def summarize(out, procs):
    files = sorted(f for f in os.listdir(os.path.join(out, "runs"))
                   if f.endswith(".npz") and ".ckpt" not in f and ".Nx" not in f and ".tmp" not in f)
    with mp.Pool(procs) as pool:
        rows = pool.map(summarize_one, [os.path.join(out, "runs", f) for f in files], chunksize=4)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(rows, f)
    print(f"summarized {len(rows)} runs -> {out}/summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "make_fast", "make_spec", "make_spec_quick", "work", "summarize", "status"])
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    a = ap.parse_args()
    for d in ("runs", "locks", "logs"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    if a.cmd in ("make", "make_fast", "make_spec", "make_spec_quick"):
        tasks = {"make": make_tasks, "make_fast": make_fast_tasks, "make_spec": make_spec_tasks, "make_spec_quick": make_spec_quick_tasks}[a.cmd]()
        with open(os.path.join(a.out, "tasks.json"), "w") as f:
            json.dump(tasks, f)
        from collections import Counter
        print(len(tasks), "tasks", Counter(t["study"] for t in tasks))
    elif a.cmd == "work":
        tasks = json.load(open(os.path.join(a.out, "tasks.json")))
        ps = [mp.Process(target=worker, args=(a.out, tasks, i)) for i in range(a.procs)]
        for p in ps: p.start()
        for p in ps: p.join()
    elif a.cmd == "summarize":
        summarize(a.out, a.procs)
    elif a.cmd == "status":
        tasks = json.load(open(os.path.join(a.out, "tasks.json")))
        done = sum(os.path.exists(paths(a.out, t["id"])[0]) for t in tasks)
        claimed = len([d for d in os.listdir(os.path.join(a.out, "locks")) if ".stale" not in d])
        print(f"done {done}/{len(tasks)}, claimed (incl. done) {claimed}")
