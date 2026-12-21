"""
Fourier coefficients of the late density profile in mode-number units:
    n(x) = sum_n f_n exp(i 2 pi n x / L),   |f_n| vs mode number n.
Columns: stable / running waves / shocks.  Rows: profile n(x); |f_n| on log-y vs linear n;
the same |f_n| on log-log with the n^-1 of a jump and the exponential front-width cutoff.

    python fourier_coeffs.py OUTNAME stable.npz waves.npz shock.npz [shock_hires.npz]
"""
import os, sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({"text.usetex": False, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 11.5, "axes.unicode_minus": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
NMAX = 100


def coeffs(path):
    z = np.load(path, allow_pickle=True)
    r = z["run"].item()
    N = r["Nx"]
    vh = z["vh"][0]                           # final state in double precision (fin_n is float32: 1e-8 floor)
    f = np.abs(vh) / N                        # |f_n|; a rigidly moving pattern has time-independent |f_n|
    x = np.linspace(0, r["L"], N, endpoint=False)
    return r, x, np.fft.irfft(vh, N), f[:N // 3], float(z["t"])


def main(name, stable, waves, shock, hires=None):
    cols = [("Stable", stable, "0.35"), ("Running waves", waves, "#2a6fc4"), ("Shocks", shock, "#c9531c")]
    fig, axs = plt.subplots(3, 3, figsize=(15, 11), gridspec_kw=dict(height_ratios=[1, 1.15, 1.15]))
    for j, (title, path, c) in enumerate(cols):
        r, x, n, f, t = coeffs(path)
        ax = axs[0, j]
        ax.plot(x, n, color=c, lw=1.5)
        ax.set_xlim(0, r["L"]); ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$n(x)$")
        if np.ptp(n) < 1e-3 * r["n0"]:
            ax.set_ylim(r["n0"] - 0.05, r["n0"] + 0.1)
        ax.set_title(f"{title}\n" + rf"$\bar n={r['n0']:g}$, $u_d={r['u_d']:g}$, $L={r['L']:.2f}$, $t={t:.0f}$", fontsize=12)
        m = np.arange(1, min(NMAX, f.size - 1) + 1)
        # row 2: as on the slide (log |f_n| vs linear n)
        ax = axs[1, j]
        m = m[f[m] > 0]
        ax.semilogy(m, f[m], ".", color=c, ms=4)
        ax.set_xlim(0, NMAX + 2); ax.set_xlabel(r"mode number $n$"); ax.set_ylabel(r"$|f_n|$")
        ax.set_title(r"$|f_n|$, log–linear (as on the slide)", fontsize=10.5)
        # row 3: log-log, all resolved modes
        ax = axs[2, j]
        mm = np.arange(1, f.size)
        mm = mm[f[mm] > 0]
        ax.loglog(mm, f[mm], ".", color=c, ms=3, label=f"Nx = {r['Nx']}")
        ax.set_xlabel(r"mode number $n$"); ax.set_ylabel(r"$|f_n|$")
        ax.set_title(r"$|f_n|$, log–log", fontsize=10.5)
        if title == "Running waves":
            p = int(np.argmax(f[1:])) + 1
            h = np.arange(1, (f.size - 1) // p + 1) * p
            rat = np.exp(np.polyfit(np.arange(1, 6), np.log(f[h[:5]]), 1)[0])
            for a in axs[1:, j]:
                a.plot(h[h <= (NMAX if a is axs[1, j] else f.size)], f[h[h <= (NMAX if a is axs[1, j] else f.size)]],
                       "o", mfc="none", mec="k", ms=7, mew=0.8)
            axs[1, j].text(0.97, 0.95, f"harmonics of $n={p}$ (circled)\n"
                           f"each harmonic $\\times{rat:.2f}$ of the previous:\nexponential decay",
                           transform=axs[1, j].transAxes, ha="right", va="top", fontsize=10)
        if title == "Shocks":
            g = np.arange(10, 31)
            A = np.exp(np.mean(np.log(f[g] * g)))                    # best |f_n| = A / n on n = 10..30
            nn = np.arange(1, f.size)
            e = np.arange(60, min(150, f.size - 1))
            b, a0 = np.polyfit(e, np.log(f[e]), 1)
            ell = -b * r["L"] / (2 * np.pi)
            for a in axs[1:, j]:
                top = NMAX if a is axs[1, j] else f.size - 1
                a.plot(nn[:top], A / nn[:top], "--", color="k", lw=1, label=r"$\propto n^{-1}$ (jump)")
                ee = np.arange(40, top)
                a.plot(ee, np.exp(a0 + b * ee), ":", color="k", lw=1.2,
                       label=rf"$\propto e^{{-{-b:.3f}\,n}}$ (front width $\ell\approx{ell:.2f}$)")
            if hires:
                r2, _, _, f2, _ = coeffs(hires)
                m2 = np.arange(1, f2.size)
                axs[2, j].loglog(m2, f2[m2], ".", color="0.6", ms=2, zorder=0, label=f"Nx = {r2['Nx']}")
            for a in axs[1:, j]:
                a.legend(fontsize=9, loc="lower left")
            sl = lambda lo, hi: np.polyfit(np.log(np.arange(lo, hi + 1)), np.log(f[lo:hi + 1]), 1)[0]
            axs[1, j].text(0.97, 0.95, f"local log-log slope:\n$n=10$–$30$: {sl(10, 30):.2f}\n$n=60$–$100$: {sl(60, 100):.2f}",
                           transform=axs[1, j].transAxes, ha="right", va="top", fontsize=10)
        if title == "Stable":
            axs[1, j].text(0.5, 0.5, "seed decayed:\nround-off level", transform=axs[1, j].transAxes,
                           ha="center", fontsize=10, color="0.3")
    fig.suptitle(r"Fourier coefficients of the density profile, $n(x)=\sum_n f_n\, e^{i2\pi n x/L}$  (late state)", fontsize=14)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=200)


if __name__ == "__main__":
    main(*sys.argv[1:])
