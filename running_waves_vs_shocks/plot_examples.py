"""
Representative long-time states (counterpart of Fig. 2 of the notes) with the evidence that the
run reached its steady regime: rms(t) and number of crests vs time, final profile, and a
space-time diagram of the final state (re-integrated from the saved final state with fine output).

    python plot_examples.py OUTNAME label1=run1.npz label2=run2.npz ...
"""
import os, sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from model import Model, Run, Solver

mpl.rcParams.update({"text.usetex": False, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 11, "axes.unicode_minus": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def spacetime(z, T=12.0, dt=0.1):
    r = z["run"].item(); mdl = z["model"].item()
    S = Solver(Model(**mdl), Run(**{k: r[k] for k in ("n0", "u_d", "L", "Nx", "seed")}))
    vh = z["vh"].copy(); frames = []
    for _ in range(int(round(T / dt))):
        frames.append(np.fft.irfft(vh[0], r["Nx"]))
        vh, _ = S.advance(vh, dt, S.max_speed(vh))
    return np.array(frames), np.arange(len(frames)) * dt


def main(name, items):
    nrow = len(items)
    fig, axs = plt.subplots(nrow, 3, figsize=(15, 2.9 * nrow), gridspec_kw=dict(width_ratios=[1.25, 1.0, 1.0]))
    axs = np.atleast_2d(axs)
    for row, (label, path) in zip(axs, items):
        z = np.load(path, allow_pickle=True)
        r = z["run"].item(); m = Model(**z["model"].item())
        x = np.linspace(0, r["L"], r["Nx"], endpoint=False)
        n = np.fft.irfft(z["vh"][0], r["Nx"])
        t = z["diag_t"]
        mt = ["stable", "type I", "type II"][m.mi_type(r["n0"], r["u_d"])]
        ax = row[0]
        ax.plot(x, n, color="#2a78d6" if mt == "type I" else "#eb6834", lw=1.4)
        ax.set_xlim(0, r["L"]); ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$n(x,t_{\rm end})$")
        ax.set_title(rf"{label}: $\bar n={r['n0']:g}$, $u_d={r['u_d']:g}$ ({mt}), $L={r['L']:.2f}$, "
                     rf"$t_{{\rm end}}={t[-1]:.0f}$ [{z['status']}]", fontsize=10)
        ax = row[1]
        ax.semilogy(t, z["diag_nrms"], color="k", lw=1)
        ax.set_xlabel(r"$t$"); ax.set_ylabel(r"rms $\delta n$")
        ax2 = ax.twinx()
        ax2.plot(t, z["diag_npk"], color="0.55", lw=1)
        ax2.set_ylabel("crests", color="0.45"); ax2.tick_params(axis="y", colors="0.45")
        ax2.set_yscale("log"); ax2.set_ylim(0.8, max(60, z["diag_npk"].max() * 1.3))
        ax = row[2]
        fr, tt = spacetime(z)
        ax.imshow(fr, origin="lower", aspect="auto", extent=[0, r["L"], 0, tt[-1]], cmap="viridis")
        ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$t-t_{\rm end}$")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{OUT}/{name}.{ext}", dpi=170)
    plt.close()


if __name__ == "__main__":
    main(sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]])
