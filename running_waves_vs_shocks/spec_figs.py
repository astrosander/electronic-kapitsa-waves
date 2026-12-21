"""
Figures of the spectral study (see spectra.py).

    python spec_figs.py spectrograms OUTNAME label=run.npz ...   # P(k,t) from the seed to the late state
    python spec_figs.py maps OUTNAME spec_summary.json ...       # late-time spectral observables in (n0, u_d)
    python spec_figs.py traces OUTNAME RUNDIR                    # k_e(t), k_g(t) along the cuts
"""
import os, sys, json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from model import Model
from spectra import linear_band, spec_obs, frames_spectrum
ALPHA_CUT = 5.0

mpl.rcParams.update({"text.usetex": False, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 11, "axes.unicode_minus": False})
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
TYPE = ["stable", "running waves", "shocks"]   # linear-theory prediction (mi_type 0, 1, 2)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=200)
    plt.close(fig)


def spectrograms(name, items):
    nrow = len(items)
    fig, axs = plt.subplots(nrow, 3, figsize=(15, 3.0 * nrow), gridspec_kw=dict(width_ratios=[1.5, 1.0, 1.0]))
    axs = np.atleast_2d(axs)
    for row, (label, path) in zip(axs, items):
        z = np.load(path, allow_pickle=True)
        r = z["run"].item(); m = Model(**z["model"].item()); L = r["L"]
        lin = linear_band(m, r["n0"], r["u_d"])
        t = z["spec_t"]; P = z["spec_P"].astype(float)
        k = 2 * np.pi * np.arange(P.shape[1]) / L
        kshow = k[-1]
        jk = k > 0
        lp = np.log10(np.maximum(P[:, jk], 1e-30))
        top = np.nanmax(lp)
        ax = row[0]
        te = np.concatenate([t, [t[-1] + (t[-1] - t[-2])]])
        dk = k[1]
        ke = np.concatenate([k[jk] - dk / 2, [k[jk][-1] + dk / 2]]); ke[0] = k[1] * 0.75
        pc = ax.pcolormesh(te, ke, lp.T, cmap="magma", vmin=top - 14, vmax=top, shading="flat", rasterized=True)
        if np.isfinite(lin["k_star"]):
            ax.axhline(lin["k_star"], color="c", lw=0.9, ls="--")
            ax.axhspan(lin["k_lo"], lin["k_hi"], color="c", alpha=0.10, lw=0)
            ax.axhline(lin["k_hi"], color="c", lw=0.7, ls=":")
        ax.set_yscale("log"); ax.set_ylim(k[1], kshow); ax.set_xlim(0, t[-1])
        ax.set_ylabel(r"$k$"); ax.set_xlabel(r"$t$")
        ax.set_title(rf"{label}: $\bar n={r['n0']:g}$, $u_d={r['u_d']:g}$ (linear theory: {TYPE[m.mi_type(r['n0'], r['u_d'])]}), "
                     rf"$L={L:.1f}$", fontsize=10)
        plt.colorbar(pc, ax=ax, pad=0.01).set_label(r"$\log_{10}|n_k|^2$")
        # spectra at a few times
        ax = row[1]
        E = P[:, 1:].sum(1)
        Elate = np.median(E[-max(3, len(E) // 10):])
        isat = int(np.argmax(E >= 0.5 * Elate))
        picks = [(0, "seed", "0.6"), (max(isat // 2, 1), "linear growth", "tab:blue"),
                 (isat, "saturation", "tab:orange"), (len(t) - 1, "late", "k")]
        for j, lab, c in picks:
            ax.loglog(k[1:], P[j, 1:], color=c, lw=1.0, label=rf"{lab} ($t={t[j]:.0f}$)")
        if np.isfinite(lin["k_star"]):
            ax.axvline(lin["k_star"], color="c", lw=0.9, ls="--")
            ax.axvspan(lin["k_lo"], lin["k_hi"], color="c", alpha=0.10, lw=0)
        ax.set_xlim(k[1], kshow); ax.set_ylim(10**(top - 14), 10**(top + 0.5))
        ax.set_xlabel(r"$k$"); ax.set_ylabel(r"$|n_k|^2$"); ax.legend(fontsize=7.5, loc="upper right")
        # late spectrum in harmonics of the dominant wavenumber, log-log
        ax = row[2]
        fin = z["fin_n"]
        Pl = frames_spectrum(fin) if len(fin) else P[-1]
        kl = 2 * np.pi * np.arange(Pl.size) / L
        ob = spec_obs(Pl, L)
        x = kl[1:] / ob["k_p"]; y = Pl[1:] / Pl[1:].max()
        ax.loglog(x, y, ".", color="k", ms=2.5)
        xx = np.logspace(0, np.log10(x[-1]), 50)
        ax.loglog(xx, xx**-2.0, color="tab:red", lw=1, ls="--", label=r"$k^{-2}$ (jump)")
        ax.set_ylim(1e-14, 2); ax.set_xlim(x[0] * 0.8, x[-1] * 1.2)
        ax.set_xlabel(r"$k/k_p$"); ax.set_ylabel(r"$|n_k|^2/\max$")
        ax.set_title(rf"late: $R={ob['R']:.2f}$, $\alpha={ob['alpha']:.2f}$, $N_h={ob['N_h']}$, "
                     rf"$k_p/k^\star={ob['k_p'] / lin['k_star']:.2f}$" if np.isfinite(lin["k_star"]) else "late", fontsize=9.5)
        ax.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    save(fig, name)


def _curves(m, n_lo, n_hi):
    ns = np.linspace(n_lo, n_hi, 200)
    return ns, np.array([m.u_c(x) for x in ns]), m.v2(ns), m.n_star()[0]


def maps(name, rows, L=16 * np.pi, seed=0):
    m = Model()
    R = [r for r in rows if abs(r["L"] - L) < 1e-3 and r["seed"] == seed and "Cut" not in r["study"]]
    n0 = np.array([r["n0"] for r in R]); u = np.array([r["u_d"] for r in R])
    dn = np.min(np.diff(np.unique(n0))); du = np.min(np.diff(np.unique(u)))
    ok = np.array([r["status"] not in ("vacuum", "blowup") and (r.get("amp_rel") or 0) > 1e-3 for r in R])
    st = np.array([(r.get("amp_rel") or 0) <= 1e-3 or r["status"] == "decayed" for r in R])
    bad = np.array([r["status"] in ("vacuum", "blowup") for r in R])
    g = lambda key: np.array([np.nan if r.get(key) is None else r[key] for r in R], float)
    panels = [
        (np.log10(g("R_late")), r"$\log_{10} R$,  $R=k_g/k_e$ (spectral steepness)", "viridis", (0, 1.5)),
        (g("k_p_late") / g("k_star"), r"$k_p/k^\star$ (dominant vs linearly fastest $k$)", "RdBu", (0, 1.2)),
        (np.minimum(g("alpha_late"), 12), r"$\alpha$: harmonics $|n_{mk_p}|^2\propto m^{-\alpha}$", "magma", (2, 10)),
    ]
    ns, uc, v2, n_star = _curves(m, n0.min() - dn / 2, n0.max() + dn / 2)
    fig, axs = plt.subplots(1, len(panels), figsize=(6.0 * len(panels), 4.9))
    for ax, (v, lab, cm, (lo, hi)) in zip(axs, panels):
        cmap = mpl.colormaps[cm]; norm = mpl.colors.Normalize(lo, hi)
        for x, y, val, o in zip(n0, u, v, ok):
            if o and np.isfinite(val):
                ax.add_patch(mpl.patches.Rectangle((x - dn / 2, y - du / 2), dn, du, color=cmap(norm(val)), lw=0))
        ax.plot(n0[st], u[st], ".", color="0.55", ms=3, label="stable (seed decays)")
        if bad.any():
            ax.plot(n0[bad], u[bad], "x", color="k", ms=4, label="cavitation/unresolved")
        ax.plot(ns, uc, "k", lw=1.6, label=r"$u_c$")
        ax.plot(ns, v2, "k--", lw=1.3, label=r"$v_2$")
        ax.axvline(n_star, color="k", ls=":", lw=1, label=rf"$n^\star={n_star:.2f}$")
        ax.set_xlim(ns[0], ns[-1]); ax.set_ylim(u.min() - du / 2, u.max() + du / 2)
        ax.set_xlabel(r"density $\bar n$"); ax.set_ylabel(r"drift velocity $u_d$")
        plt.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01).set_label(lab)
    axs[0].legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.suptitle(rf"late-time density spectra, $L={L:.1f}$, seed {seed}  ({ok.sum()} runs with a pattern)", fontsize=12)
    plt.tight_layout()
    save(fig, name)


def histograms(name, rows):
    """How cleanly do the observables split the two linear types (all boxes and seeds)?"""
    R = [r for r in rows if r["status"] not in ("vacuum", "blowup") and (r.get("amp_rel") or 0) > 1e-3]
    keys = [("R_late", r"$\log_{10} R$", np.log10, (0, 2.2)), ("alpha_late", r"$\alpha$", lambda x: np.minimum(x, 14), (1, 14)),
            ("kp_ratio", r"$\log_{10}(k_p/k^\star)$", np.log10, (-2.2, 0.3))]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, (key, lab, f, rng) in zip(axs, keys):
        for typ, c in ((1, "#2a78d6"), (2, "#eb6834")):
            if key == "kp_ratio":
                v = np.array([r["k_p_late"] / r["k_star"] for r in R if r["mi_type"] == typ and r.get("k_p_late")], float)
            else:
                v = np.array([r[key] for r in R if r["mi_type"] == typ and r.get(key) is not None], float)
            v = f(v[np.isfinite(v)])
            ax.hist(v, bins=60, range=rng, color=c, alpha=0.6, label=f"linear theory: {TYPE[typ]} ({v.size} runs)")
        ax.set_xlabel(lab); ax.legend(fontsize=8)
    plt.tight_layout()
    save(fig, name)


def traces(name, rundir):
    """Total power, dominant wavenumber k_p/k* and harmonic exponent alpha vs time along the three cuts."""
    files = sorted(f for f in os.listdir(rundir) if f.endswith(".npz") and ".ckpt" not in f and ".Nx" not in f and ".tmp" not in f)
    cuts = {"n2.000": ("u", r"cut $\bar n=2$"), "n4.500": ("u", r"cut $\bar n=4.5$"), "u3.400": ("n", r"cut $u_d=3.4$")}
    fig, axs = plt.subplots(3, 3, figsize=(16, 10.5), sharex=True, constrained_layout=True)
    for col, (tag, (var, title)) in enumerate(cuts.items()):
        vals = []
        for f in (f for f in files if f"_{tag}_" in f):
            z = np.load(os.path.join(rundir, f), allow_pickle=True)
            r = z["run"].item(); m = Model(**z["model"].item())
            vals.append((r["u_d"] if var == "u" else r["n0"], z, r, m))
        if not vals:
            continue
        vals.sort(key=lambda x: x[0])
        cmap = mpl.colormaps["viridis"]; norm = mpl.colors.Normalize(min(v[0] for v in vals), max(v[0] for v in vals))
        for v, z, r, m in vals:
            lin = linear_band(m, r["n0"], r["u_d"])
            if not np.isfinite(lin["k_star"]):
                continue
            t = np.maximum(z["spec_t"], 1.0); P = z["spec_P"]
            ob = [spec_obs(p, r["L"]) for p in P]
            c = cmap(norm(v)); ls = "-" if m.mi_type(r["n0"], r["u_d"]) == 1 else "--"
            axs[0, col].loglog(t, [o["E"] for o in ob], color=c, lw=0.9, ls=ls)
            axs[1, col].loglog(t, [o["k_p"] / lin["k_star"] for o in ob], color=c, lw=0.9, ls=ls)
            axs[2, col].semilogx(t, [min(o["alpha"], 16) for o in ob], color=c, lw=0.9, ls=ls)
        axs[0, col].set_title(title + "   (linear theory: solid = running waves, dashed = shocks)", fontsize=10.5)
        fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs[:, col], pad=0.01, aspect=40,
                     label=r"$u_d$" if var == "u" else r"$\bar n$")
        axs[2, col].set_xlabel(r"$t$")
        axs[1, col].axhline(1, color="0.5", lw=0.8)
        axs[2, col].axhline(2, color="tab:red", lw=0.8, ls=":")
        axs[2, col].axhline(ALPHA_CUT, color="0.5", lw=0.8)
        axs[2, col].set_ylim(0, 16.5)
    axs[0, 0].set_ylabel(r"fluctuation power $\sum_k |n_k|^2$")
    axs[1, 0].set_ylabel(r"dominant $k_p/k^\star$")
    axs[2, 0].set_ylabel(r"harmonic exponent $\alpha$ ($2$ = jump)")
    save(fig, name)


if __name__ == "__main__":
    cmd, name = sys.argv[1], sys.argv[2]
    if cmd == "spectrograms":
        spectrograms(name, [a.split("=", 1) for a in sys.argv[3:]])
    elif cmd == "maps":
        rows = []
        for p in sys.argv[3:]:
            rows += json.load(open(p))
        Ls = sorted({round(r["L"], 4) for r in rows})
        for L in Ls:
            for s in sorted({r["seed"] for r in rows if round(r["L"], 4) == L}):
                if sum(1 for r in rows if round(r["L"], 4) == L and r["seed"] == s) > 50:
                    maps(f"{name}_L{L:.0f}_s{s}", rows, L=L, seed=s)
        histograms(name + "_hist", rows)
    elif cmd == "traces":
        traces(name, sys.argv[3])
