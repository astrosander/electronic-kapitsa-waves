"""
Phase diagram from the long-time simulations (sweep.py summarize -> summary.json).

    python plot_results.py SUMMARY.json [SUMMARY2.json ...]

Long-time state of each run (last frames, after the steady-state test of model.py):
  stable     : the seed decayed (amp < 1e-3 n0)
  shock      : front much thinner than the pattern period, S = max|n_x| lambda / (pi amp) > S_SHOCK
               (S = 1 for a sinusoid), i.e. a sharp jump separating smooth regions
  waves      : periodic train of smooth waves (S <= S_SHOCK) moving rigidly (traveling-wave residual small)
  irregular  : no steady traveling state (rms or crest number keeps changing; spatio-temporal chaos)
"""
import os, sys, json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update({"text.usetex": False, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 12, "axes.unicode_minus": False})
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
C_I, C_II, C_X, C_ST = "#2a78d6", "#eb6834", "#1baf7a", "#8c8b86"
S_SHOCK = 8.0
STYLE = {"waves": dict(c=C_I, m="o", label="running waves"),
         "shock": dict(c=C_II, m="^", label="shock"),
         "irregular": dict(c=C_X, m="s", label="irregular (no steady state)"),
         "stable": dict(c=C_ST, m=".", label="stable (seed decays)")}


def classify(r):
    if r["status"] in ("blowup", "vacuum"):
        return "unresolved"
    if r["amp_rel"] < 1e-3 or r["status"] == "decayed":
        return "stable"
    steady = r["status"] == "steady" or (r["rms_last_relvar"] < 0.05 and r["npk_last_min"] == r["npk_last_max"]
                                         and r["tw_residual"] < 0.05)
    if r["S"] > S_SHOCK and (steady or r["npk_end"] <= 2):
        return "shock"
    if not steady:
        return "irregular"
    return "waves"


def load(paths):
    rows = []
    for p in paths:
        rows += json.load(open(p))
    seen = {}
    for r in rows:                           # several summaries may contain the same run
        seen[r["file"]] = r
    rows = list(seen.values())
    for r in rows:
        r["state"] = classify(r)
        r["study"] = r["file"].split("_")[0]
    return rows


def background(ax, lc, u_lo, u_hi):
    n, uc, v2, ns = lc["n"], lc["u_c"], lc["v2"], float(lc["n_star"])
    ax.fill_between(n, u_lo, uc, color=C_ST, alpha=0.13, lw=0)
    ax.fill_between(n, uc, np.minimum(v2, u_hi), where=n <= ns, color=C_I, alpha=0.16, lw=0)
    ax.fill_between(n, np.minimum(np.maximum(v2, uc), u_hi), u_hi, color=C_II, alpha=0.16, lw=0)
    ax.plot(n, uc, color="k", lw=1.5)
    ax.plot(n, v2, color="k", lw=1.2, ls="--")
    ax.axvline(ns, color="0.3", lw=0.9, ls=":")


def fig_phase_diagram(rows, lc, study="main", tag=""):
    R = [r for r in rows if r["study"] == study]
    if not R:
        return
    n_lo, n_hi = min(r["n0"] for r in R) - 0.1, max(r["n0"] for r in R) + 0.1
    u_lo, u_hi = min(r["u_d"] for r in R) - 0.05, max(r["u_d"] for r in R) + 0.05
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    background(ax, lc, u_lo, u_hi)
    for st, s in STYLE.items():
        P = [r for r in R if r["state"] == st]
        if not P:
            continue
        conv = np.array([r["status"] in ("steady", "decayed") or st == "irregular" for r in P])
        x = np.array([r["n0"] for r in P]); y = np.array([r["u_d"] for r in P])
        ms = 9 if st == "stable" else 5.5
        ax.plot(x[conv], y[conv], s["m"], color=s["c"], ms=ms, mec="white", mew=0.4, ls="none")
        ax.plot(x[~conv], y[~conv], s["m"], color="none", ms=ms, mec=s["c"], mew=1.0, ls="none")
    U = [r for r in R if r["state"] == "unresolved"]
    if U:
        ax.plot([r["n0"] for r in U], [r["u_d"] for r in U], "x", color="k", ms=5)
    ax.set_xlim(n_lo, n_hi); ax.set_ylim(u_lo, u_hi)
    ax.set_xlabel(r"density $\bar n$"); ax.set_ylabel(r"drift velocity $u_d$")
    handles = [Line2D([], [], marker=s["m"], color=s["c"], ls="none", ms=8 if k != "stable" else 11, label=s["label"])
               for k, s in STYLE.items()]
    handles += [Line2D([], [], marker="o", color="none", mec="0.3", ls="none", ms=7,
                       label="open: $t_{\\max}$ reached before steady"),
                Line2D([], [], color="k", lw=1.5, label=r"$u_c(\bar n)$ linear onset"),
                Line2D([], [], color="k", lw=1.2, ls="--", label=r"$v_2(\bar n)$, $c_2=0$"),
                Line2D([], [], color="0.3", lw=0.9, ls=":", label=rf"$n^\star={float(lc['n_star']):.3f}$"),
                mpl.patches.Patch(color=C_I, alpha=0.3, label="linear: type I"),
                mpl.patches.Patch(color=C_II, alpha=0.3, label="linear: type II")]
    if U:
        handles.append(Line2D([], [], marker="x", color="k", ls="none", label="unresolved at $N_x=8192$"))
    ax.legend(handles=handles, fontsize=8.5, loc="upper right", framealpha=0.94, ncol=2)
    ax.set_title(rf"long-time state, $L={R[0]['L']:.1f}$ (seed {R[0]['seed']})", fontsize=12)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{OUT}/phase_diagram_simulations{tag}.{ext}", dpi=200)
    plt.close()


def fig_maps(rows, lc, study="main"):
    R = [r for r in rows if r["study"] == study and r["state"] != "unresolved"]
    if not R:
        return
    x = np.array([r["n0"] for r in R]); y = np.array([r["u_d"] for r in R])
    amp = np.array([r["amp_rel"] for r in R]); npk = np.array([r["npk_end"] for r in R])
    S = np.array([r["S"] for r in R])
    pat = amp >= 1e-3
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    specs = [(amp, r"$(n_{\max}-n_{\min})/\bar n$", mpl.colors.LogNorm(1e-2, 5), "viridis"),
             (npk, r"number of crests in $L$", mpl.colors.LogNorm(1, 60), "viridis"),
             (S, r"steepness $S=\max|\partial_x n|\,\lambda/(\pi\,\Delta n)$", mpl.colors.LogNorm(1, 300), "viridis")]
    for ax, (v, lab, norm, cmap) in zip(axs, specs):
        background(ax, lc, y.min() - 0.05, y.max() + 0.05)
        sc = ax.scatter(x[pat], y[pat], c=v[pat], norm=norm, cmap=cmap, s=16, marker="s", lw=0)
        ax.plot(x[~pat], y[~pat], ".", color=C_ST, ms=3)
        plt.colorbar(sc, ax=ax, label=lab)
        ax.set_xlim(x.min() - 0.1, x.max() + 0.1); ax.set_ylim(y.min() - 0.05, y.max() + 0.05)
        ax.set_xlabel(r"$\bar n$")
    axs[0].set_ylabel(r"$u_d$")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{OUT}/phase_maps.{ext}", dpi=200)
    plt.close()


def table(rows, study="main"):
    R = [r for r in rows if r["study"] == study]
    states = ["waves", "shock", "irregular", "stable", "unresolved"]
    print(f"\n[{study}] {len(R)} runs; rows: linear type, columns: long-time state")
    print(f"{'':10s}" + "".join(f"{s:>12s}" for s in states))
    for t, name in [(0, "stable"), (1, "type I"), (2, "type II")]:
        cnt = [sum(1 for r in R if r["mi_type"] == t and r["state"] == s) for s in states]
        print(f"{name:10s}" + "".join(f"{c:12d}" for c in cnt))
    st = {}
    for r in R:
        st[r["status"]] = st.get(r["status"], 0) + 1
    print("solver status:", st)


if __name__ == "__main__":
    rows = load(sys.argv[1:])
    lc = np.load(os.path.join(OUT, "phase_curves.npz"))
    for s in ["main", "seed", "L", "notes", "DnDp"]:
        table(rows, s)
    fig_phase_diagram(rows, lc, "main")
    fig_phase_diagram(rows, lc, "seed", tag="_seed1")
    fig_maps(rows, lc, "main")
    json.dump(rows, open(os.path.join(OUT, "classified_runs.json"), "w"))
