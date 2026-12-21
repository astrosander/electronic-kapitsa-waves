"""
The two summary images:
  1) phase diagram from linear stability analysis: white = stable, red = type I MI (running waves),
     blue = type II MI (shocks);
  2) max(d_x n) / min(d_x n) of the long-time state of every simulation in the (n0, u_d) plane
     (-1: symmetric running waves, -> 0: one-sided steep front = shock).

    python phase_diagrams.py [summary.json ...]
"""
import os, sys, json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from model import Model

mpl.rcParams.update({"text.usetex": False, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 13, "axes.unicode_minus": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
RED, BLUE = "#d62728", "#1f5fbf"
m = Model()
N_LO, N_HI, U_LO, U_HI = 0.9, 6.1, 1.95, 4.65


def curves():
    ns = np.linspace(N_LO, N_HI, 261)
    return ns, np.array([m.u_c(x) for x in ns]), m.v2(ns), m.n_star()[0]


def boundaries(ax, ns, uc, v2, n_star, color="k"):
    ax.plot(ns, uc, color=color, lw=1.6, label=r"$u_c(\bar n)$: linear onset")
    ax.plot(ns, v2, color=color, lw=1.3, ls="--", label=r"$v_2(\bar n)$: $\partial_k^2\,\mathrm{Im}\,\omega|_{k=0}=0$")
    ax.axvline(n_star, color=color, lw=1.0, ls=":", label=rf"$n^\star={n_star:.3f}$")


def image_linear(ns, uc, v2, n_star):
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.set_facecolor("white")
    ax.fill_between(ns, uc, np.minimum(v2, U_HI), where=ns <= n_star + 1e-9, color=RED, alpha=0.75, lw=0,
                    label="type I MI: running waves")
    ax.fill_between(ns, np.minimum(np.maximum(v2, uc), U_HI), U_HI, color=BLUE, alpha=0.75, lw=0,
                    label="type II MI: shocks")
    boundaries(ax, ns, uc, v2, n_star)
    ax.set_xlim(N_LO, N_HI); ax.set_ylim(U_LO, U_HI)
    ax.set_xlabel(r"density $\bar n$"); ax.set_ylabel(r"drift velocity $u_d$")
    ax.text(5.0, 2.15, "stable", fontsize=14, ha="center")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.95)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{OUT}/image1_phase_diagram_linear.{ext}", dpi=220)
    plt.close()


def image_gradient_ratio(rows, ns, uc, v2, n_star):
    R = [r for r in rows if r.get("gratio_last") is not None]
    n0 = np.array([r["n0"] for r in R]); u = np.array([r["u_d"] for r in R])
    g = np.array([r["gratio_last"] for r in R], dtype=float)
    pattern = np.array([r["status"] not in ("decayed", "vacuum", "blowup") and r["amp_rel"] > 1e-3 for r in R])
    st = np.array([r["status"] == "decayed" or r["amp_rel"] <= 1e-3 for r in R])
    dn, du = 0.2, 0.1
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    cmap = mpl.colormaps["RdYlBu"]
    for x, y, v, p in zip(n0, u, g, pattern):
        if not p or not np.isfinite(v):
            continue
        ax.add_patch(mpl.patches.Rectangle((x - dn / 2, y - du / 2), dn, du, color=cmap((v + 1) / 1.0), lw=0))
    ax.plot(n0[st], u[st], ".", color="0.55", ms=3, label="seed decays (stable)")
    vac = np.array([r["status"] in ("vacuum", "blowup") for r in R])
    if vac.any():
        ax.plot(n0[vac], u[vac], "x", color="k", ms=5, label="cavitation")
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-1, 0), cmap=cmap)
    cb = plt.colorbar(sm, ax=ax)
    cb.set_label(r"$\max_x(\partial_x n)\,/\,\min_x(\partial_x n)$  (late-time average)")
    boundaries(ax, ns, uc, v2, n_star)
    ax.set_xlim(N_LO, N_HI); ax.set_ylim(U_LO, U_HI)
    ax.set_xlabel(r"density $\bar n$"); ax.set_ylabel(r"drift velocity $u_d$")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.95)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{OUT}/image2_gradient_ratio.{ext}", dpi=220)
    plt.close()


if __name__ == "__main__":
    ns, uc, v2, n_star = curves()
    image_linear(ns, uc, v2, n_star)
    rows = []
    for p in sys.argv[1:]:
        rows += json.load(open(p))
    if rows:
        image_gradient_ratio(rows, ns, uc, v2, n_star)
