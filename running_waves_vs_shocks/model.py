"""
Model, linear theory and long-time solver for testing the notes
"Running Waves and Shocks in Dirac Fluids" (P. Liong) against arXiv:2512.16571.

Equations are the ones integrated by `instability/dn_vs_ud/main.py` (Eq. 27 of the SI, m = e = 1):
    dn/dt = -dp/dx + Dn d2n/dx2
    dp/dt = -gamma(n) p - d/dx(U n^2/2 + p^2/n) + n E + Dp d2p/dx2
    gamma(n) = gamma0 exp(-n/w),   E = gamma(nbar) u_d   (main.py "field" mode)
Same pseudo-spectral discretization (periodic box, 2/3 de-aliasing, density floor), but time
stepping is ETDRK4 (Kassam & Trefethen 2005) with the diffusion terms integrated exactly,
instead of BDF with a dense finite-difference Jacobian, so that t ~ 1e4 runs are cheap.
"""
import os
import time
import numpy as np
from dataclasses import dataclass, asdict
from numpy.fft import rfft, irfft
from scipy.optimize import brentq
from scipy.signal import find_peaks


@dataclass
class Model:
    U: float = 1.0
    gamma0: float = 2.5
    w: float = 5.0
    Dn: float = 0.5
    Dp: float = 0.1

    def gamma(self, n):
        return self.gamma0 * np.exp(-n / self.w)

    # ---------------- linear theory ----------------
    def growth(self, k, n, u, both=False):
        """Re s(k) of the two roots of
        (s + Dn k^2)(s + gamma + Dp k^2 + i k Pi_p) - i k Lambda + k^2 Pi_n = 0,
        s = -i omega, i.e. Re s = Im omega of Eq. (3) of the notes / Eq. (19) of the paper."""
        k = np.asarray(k, dtype=float)
        g = self.gamma(n); gn = -g / self.w; p = n * u
        Pn = self.U * n - u**2; Pp = 2 * u; Lam = (gn - g / n) * p
        b = (self.Dn + self.Dp) * k**2 + g + 1j * k * Pp
        c = self.Dn * k**2 * (g + self.Dp * k**2 + 1j * k * Pp) - 1j * k * Lam + k**2 * Pn
        sq = np.sqrt(b**2 - 4 * c)
        s1, s2 = (-b + sq) / 2, (-b - sq) / 2
        if both:
            return s1.real, s2.real
        return np.maximum(s1.real, s2.real)

    def c2(self, n, u):
        """k^2 coefficient of Im omega(k), Eq. (4) of the notes."""
        g = self.gamma(n); gn = -g / self.w
        return gn**2 * n**2 * u**2 / g**3 - self.U * n / g - self.Dn

    def Q(self, n, u):
        """k^4 coefficient of Im omega(k) (derived with sympy, see linear_theory.py)."""
        g = self.gamma(n); gn = -g / self.w; U = self.U; dD = self.Dn - self.Dp
        br = (U * g**5 * dD - 6 * U * g**2 * gn**2 * n**2 * u**2
              + g**4 * (2 * dD * gn * u**2 + U**2 * n)
              - 3 * g**3 * gn**2 * n * u**2 * dD + 5 * gn**4 * n**3 * u**4)
        return -n * br / g**7

    def v2(self, n):
        """Drift velocity at which the k^2 curvature vanishes."""
        g = self.gamma(n); gn = -g / self.w
        return np.sqrt(g**2 * (self.Dn * g + self.U * n) / (gn**2 * n**2))

    def Qtilde(self, n):
        return self.Q(n, self.v2(n))

    def n_star(self, lo=0.05, hi=50.0):
        nn = np.linspace(lo, hi, 4000)
        q = np.array([self.Qtilde(x) for x in nn])
        idx = np.where(np.diff(np.sign(q)) != 0)[0]
        return [brentq(self.Qtilde, nn[i], nn[i + 1], xtol=1e-12) for i in idx]

    def sigma_max(self, n, u, kmax=12.0, nk=6000):
        k = np.linspace(kmax / nk, kmax, nk)
        s = self.growth(k, n, u)
        i = int(np.argmax(s))
        return s[i], k[i]

    def unstable(self, n, u):
        return self.c2(n, u) > 0 or self.sigma_max(n, u)[0] > 1e-12

    def u_c(self, n, u_hi=None):
        """Smallest drift velocity with a growing mode (full dispersion, any k)."""
        hi = u_hi if u_hi is not None else 1.05 * self.v2(n) + 1e-3
        lo = 0.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.unstable(n, mid):
                hi = mid
            else:
                lo = mid
        return hi

    def mi_type(self, n, u):
        """0: stable, 1: type I (k=0 local max of Im omega, three humps),
        2: type II (k=0 local min, two humps / long waves unstable)."""
        if not self.unstable(n, u):
            return 0
        return 2 if self.c2(n, u) > 0 else 1


# ---------------- solver ----------------
@dataclass
class Run:
    n0: float = 3.0
    u_d: float = 3.1
    L: float = 16 * np.pi
    Nx: int = 1024
    seed: int = 0
    eps: float = 1e-3          # rms relative amplitude of the random seed in n and p
    k_seed: float = 6.0        # seed all modes with k <= k_seed
    n_floor: float = 1e-7
    cfl: float = 0.5
    dt_diag: float = 1.0
    dt_snap: float = 10.0      # low-resolution spacetime sampling
    nx_snap: int = 256
    final_window: float = 60.0  # full-resolution frames at the end
    dt_spec: float = 5.0        # full-resolution spectrum |n_k|^2 every dt_spec for t < t_spec_switch,
    dt_spec_late: float = 25.0  # then every dt_spec_late (0 disables spectrum recording)
    t_spec_switch: float = 2000.0
    t_min: float = 3000.0
    t_max: float = 30000.0
    steady_tol: float = 0.02
    steady_w: float = 500.0     # minimum length of the steady-state test window
    wall_max: float = float("inf")


def _etdrk4_coeffs(Lv, h, M=32):
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = h * Lv[..., None] + r
    E = np.exp(h * Lv); E2 = np.exp(h * Lv / 2)
    Qc = h * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=-1))
    f1 = h * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR**2)) / LR**3, axis=-1))
    f2 = h * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR**3, axis=-1))
    f3 = h * np.real(np.mean((-4 - 3 * LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3, axis=-1))
    return E, E2, Qc, f1, f2, f3


def count_peaks(n, rel_prom=0.25):
    """Number of prominent maxima of a periodic profile."""
    amp = n.max() - n.min()
    if amp <= 0:
        return 0
    N = n.size
    ext = np.concatenate([n, n, n])
    pk, _ = find_peaks(ext, prominence=rel_prom * amp)
    return int(np.sum((pk >= N) & (pk < 2 * N)))


class Solver:
    def __init__(self, model: Model, run: Run):
        self.m, self.r = model, run
        N = run.Nx
        self.x = np.linspace(0.0, run.L, N, endpoint=False)
        self.dx = run.L / N
        self.k = 2 * np.pi * np.fft.rfftfreq(N, d=self.dx)
        self.ik = 1j * self.k
        self.mask = (np.arange(self.k.size) < N // 3).astype(float)   # main.py filter_23
        self.Lv = np.stack([-model.Dn * self.k**2, -model.Dp * self.k**2])
        self.E = model.gamma(run.n0) * run.u_d                          # main.py E_base_from_drift
        self._coef = {}

    # nonlinear (+ advective) part, identical to main.py rhs() minus the diffusion terms
    def N(self, vh):
        m, r = self.m, self.r
        n = irfft(vh[0], r.Nx); p = irfft(vh[1], r.Nx)
        ne = np.maximum(n, r.n_floor)
        Pi = 0.5 * m.U * ne**2 + p**2 / ne
        f = ne * self.E - m.gamma0 * np.exp(-ne / m.w) * p
        out = np.empty_like(vh)
        out[0] = -self.ik * vh[1]
        out[1] = rfft(f) - self.ik * rfft(Pi)
        out *= self.mask
        return out

    def rhs_physical(self, n, p):
        """Full right-hand side on the grid (for cross-checking against main.py)."""
        vh = np.stack([rfft(n), rfft(p)])
        d = self.N(vh) + self.Lv * vh * self.mask
        return irfft(d[0], self.r.Nx), irfft(d[1], self.r.Nx)

    def initial(self):
        r = self.r
        rng = np.random.default_rng(r.seed)
        ms = np.arange(1, int(r.k_seed * r.L / (2 * np.pi)) + 1)
        def field():
            a, b = rng.standard_normal((2, ms.size))
            f = (a[:, None] * np.cos(2 * np.pi * ms[:, None] * self.x / r.L)
                 + b[:, None] * np.sin(2 * np.pi * ms[:, None] * self.x / r.L)).sum(0)
            return f / np.sqrt(np.mean(f**2))
        n = r.n0 * (1 + r.eps * field())
        p = r.n0 * r.u_d * (1 + r.eps * field())
        vh = np.stack([rfft(n), rfft(p)]) * self.mask
        return vh

    def max_speed(self, vh):
        n = irfft(vh[0], self.r.Nx); p = irfft(vh[1], self.r.Nx)
        ne = np.maximum(n, self.r.n_floor)
        return float(np.max(np.abs(p / ne) + np.sqrt(self.m.U * ne)))

    def advance(self, vh, T, cmax):
        """Advance by exactly T with nsteps ETDRK4 steps, dt <= cfl*dx/cmax."""
        nsteps = max(1, int(np.ceil(T * cmax / (self.r.cfl * self.dx))))
        if nsteps not in self._coef:
            if len(self._coef) > 64:
                self._coef.clear()
            self._coef[nsteps] = _etdrk4_coeffs(self.Lv, T / nsteps)
        E, E2, Qc, f1, f2, f3 = self._coef[nsteps]
        for _ in range(nsteps):
            Nv = self.N(vh)
            a = E2 * vh + Qc * Nv
            Na = self.N(a)
            b = E2 * vh + Qc * Na
            Nb = self.N(b)
            c = E2 * a + Qc * (2 * Nb - Nv)
            Nc = self.N(c)
            vh = E * vh + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        return vh, nsteps

    def diagnostics(self, vh):
        r = self.r
        n = irfft(vh[0], r.Nx); p = irfft(vh[1], r.Nx)
        dn = irfft(self.ik * vh[0], r.Nx)
        P = np.abs(vh[0][1:r.Nx // 3])**2
        mdom = int(np.argmax(P)) + 1
        npk = count_peaks(n)
        ne = np.maximum(n, r.n_floor)
        return dict(nrms=np.sqrt(np.mean((n - n.mean())**2)), nmax=n.max(), nmin=n.min(), gmax=dn.max(), gmin=dn.min(), J=p.mean(),
                    v=np.mean(p / ne), mdom=mdom, npk=npk, Pdom_frac=P[mdom - 1] / P.sum())


DIAG_KEYS = ["t", "nrms", "nmax", "nmin", "gmax", "gmin", "J", "v", "mdom", "npk", "Pdom_frac", "dt"]


def is_steady(D, t, tol, wmin=500.0):
    """Amplitude flat (relative variation < tol) over the last window W and its mean equal to that
    of the previous window, and the number of peaks constant over both windows."""
    W = max(wmin, 0.25 * t)
    tt = D["t"]
    if t < 2 * W:
        return False
    amp = D["nrms"]
    last = tt > t - W
    prev = (tt > t - 2 * W) & ~last
    a1, a0 = amp[last], amp[prev]
    if a1.mean() <= 0:
        return False
    flat = (a1.max() - a1.min()) / a1.mean() < tol
    same = abs(a1.mean() - a0.mean()) / a1.mean() < tol
    both = tt > t - 2 * W
    npk_const = np.all(D["npk"][both] == D["npk"][-1])
    return bool(flat and same and npk_const)


def is_decayed(D):
    return D["nrms"][-1] < 1e-2 * D["nrms"][0]


def simulate(model: Model, run: Run, out_path, ckpt_every_wall=600.0, log=print):
    """Integrate until steady (after t_min) or t_max; checkpoint/resume through out_path + '.ckpt.npz'."""
    S = Solver(model, run)
    ck = out_path + ".ckpt.npz"
    nsnap = run.nx_snap
    stride = run.Nx // nsnap
    if os.path.exists(ck):
        z = np.load(ck, allow_pickle=True)
        vh = z["vh"]; t = float(z["t"])
        diag = {k_: list(z["diag_" + k_]) for k_ in DIAG_KEYS}
        snaps = list(z["snaps"]); tsnap = list(z["tsnap"])
        spec = list(z["spec_P"]) if "spec_P" in z.files else []
        tspec = list(z["spec_t"]) if "spec_t" in z.files else []
        fin_n = list(z["fin_n"]); fin_p = list(z["fin_p"]); fin_t = list(z["fin_t"])
        wall0 = float(z["wall"])
        log(f"resume t={t:.1f}")
    else:
        vh = S.initial(); t = 0.0
        diag = {k_: [] for k_ in DIAG_KEYS}
        snaps, tsnap, fin_n, fin_p, fin_t = [], [], [], [], []
        spec, tspec = [], []
        wall0 = 0.0
    tw = time.time(); last_ck = tw
    status = "running"
    dt_used = np.nan
    next_snap = (np.floor(t / run.dt_snap + 1e-9) + 1) * run.dt_snap if tsnap else 0.0
    nspec = run.Nx // 3

    def spec_step(tt):
        return run.dt_spec if tt < run.t_spec_switch else run.dt_spec_late
    next_spec = (tspec[-1] + spec_step(tspec[-1])) if tspec else 0.0

    def record():
        d = S.diagnostics(vh)
        diag["t"].append(t); diag["dt"].append(dt_used)
        for k_ in DIAG_KEYS[1:-1]:
            diag[k_].append(d[k_])

    def save(path, final=False):
        D = {"diag_" + k_: np.asarray(v) for k_, v in diag.items()}
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, vh=vh, t=t, snaps=np.asarray(snaps, dtype=np.float32),
                            tsnap=np.asarray(tsnap), spec_P=np.asarray(spec, dtype=np.float32),
                            spec_t=np.asarray(tspec), fin_n=np.asarray(fin_n, dtype=np.float32),
                            fin_p=np.asarray(fin_p, dtype=np.float32), fin_t=np.asarray(fin_t),
                            wall=wall0 + time.time() - tw, status=status,
                            model=np.array(asdict(model)), run=np.array(asdict(run)), **D)
        os.replace(tmp, path)

    if not diag["t"]:
        record()
    while True:
        if t >= next_snap - 1e-9:
            snaps.append(irfft(vh[0], run.Nx)[::stride]); tsnap.append(t)
            next_snap += run.dt_snap
        if run.dt_spec > 0 and t >= next_spec - 1e-9:
            spec.append((np.abs(vh[0][:nspec]) / run.Nx)**2); tspec.append(t)   # |n_k|^2, k_m = 2 pi m / L
            next_spec += spec_step(t)
        cmax = S.max_speed(vh)
        vh, ns = S.advance(vh, run.dt_diag, cmax)
        dt_used = run.dt_diag / ns
        t = round(t + run.dt_diag, 9)
        if not np.all(np.isfinite(vh)):
            status = "blowup"
            break
        record()
        n_now = irfft(vh[0], run.Nx)
        fin_n.append(n_now); fin_p.append(irfft(vh[1], run.Nx)); fin_t.append(t)
        keep = int(round(run.final_window / run.dt_diag))
        if len(fin_t) > keep:
            del fin_n[0], fin_p[0], fin_t[0]
        if n_now.min() <= 10 * run.n_floor:
            status = "vacuum"
            break
        if t >= run.t_min and int(round(t)) % 25 == 0:
            D = {k_: np.asarray(v) for k_, v in diag.items()}
            if is_decayed(D):
                status = "decayed"
                break
            if is_steady(D, t, run.steady_tol, run.steady_w):
                status = "steady"
                break
        if t >= run.t_max:
            status = "tmax"
            break
        if wall0 + time.time() - tw > run.wall_max:
            status = "wall"
            break
        if time.time() - last_ck > ckpt_every_wall:
            save(ck); last_ck = time.time()
            log(f"t={t:.0f} amp={diag['nmax'][-1]-diag['nmin'][-1]:.3e} npk={diag['npk'][-1]} dt={dt_used:.2e}")
    save(out_path, final=True)
    if os.path.exists(ck):
        os.remove(ck)
    return status
