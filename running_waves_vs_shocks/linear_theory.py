"""
Linear-theory part of the check of the notes "Running Waves and Shocks in Dirac Fluids":
  - symbolic small-k expansion Im w = c2 k^2 + Q k^4 + ... (checks Eq. 4 of the notes),
  - Fig. 1 of the notes (three humps = type I, two humps = type II),
  - Q~(n) = Q(n, v2(n)) and the critical density n*,
  - analytic phase diagram in the (n0, u_d) plane,
  - n* versus Dp/Dn (n* exists only for Dn > Dp; Dn = Dp has no type I at all).
Parameters are those of `instability/dn_vs_ud/main.py`: U = 1, gamma0 = 2.5, w = 5, Dn = 0.5, Dp = 0.1.
"""
import os
import numpy as np
import sympy as sp
import matplotlib as mpl
import matplotlib.pyplot as plt
from model import Model

mpl.rcParams.update({"text.usetex": False, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 12, "axes.unicode_minus": False})
C_I, C_II, C_ST = "#2a78d6", "#eb6834", "#8c8b86"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
m = Model()


def symbolic_series():
    k = sp.symbols("k")
    n, u, g, gn, U, Dn, Dp = sp.symbols("n u gamma gamma_n U D_n D_p", real=True)
    a = sp.symbols("a1:5")
    s = sum(a[j] * k**(j + 1) for j in range(4))
    F = sp.expand((s + Dn * k**2) * (s + g + Dp * k**2 + 2 * sp.I * k * u)
                  - sp.I * k * (gn - g / n) * n * u + k**2 * (U * n - u**2))
    sol = {}
    for j in range(4):
        sol[a[j]] = sp.solve(sp.expand(F.coeff(k, j + 1).subs(sol)), a[j])[0]
    re = lambda e: sp.simplify(sp.re(sp.expand_complex(e)))
    c2, c3, Q = re(sol[a[1]]), re(sol[a[2]]), re(sol[a[3]])
    notes = (n * u)**2 / g**3 * gn**2 - U * n / g - Dn
    print("Re a2 - (Eq. 4 of the notes) =", sp.simplify(c2 - notes), "  Re a3 =", c3)
    num = sp.lambdify((n, u, g, gn, U, Dn, Dp), Q)
    for (nn, uu) in [(3.0, 3.1), (3.43, 3.03), (1.0, 3.5)]:
        gg = m.gamma(nn)
        assert np.isclose(num(nn, uu, gg, -gg / m.w, m.U, m.Dn, m.Dp), m.Q(nn, uu))
    print("Q (k^4 coefficient) =", sp.factor(Q))


def fig_growth_rates():
    k = np.linspace(-4, 4, 4001)
    cases = [(3.0, 3.10, C_I, "type I MI (three humps)"), (3.43, 3.03, C_II, "type II MI (two humps)")]
    fig, axs = plt.subplots(2, 1, figsize=(5.6, 6.4), sharex=True)
    for ax, (n0, u, c, title) in zip(axs, cases):
        s = m.growth(k, n0, u)
        kp = k[k > 0]; sp_ = s[k > 0]; i = np.argmax(sp_)
        ax.axhline(0, color="0.6", lw=0.8); ax.axvline(0, color="0.6", lw=0.8)
        ax.plot(k, s, color=c, lw=2)
        ax.plot([-kp[i], kp[i]], [sp_[i]] * 2, "o", color=c, ms=7, mec="white", mew=1.2)
        ax.annotate(rf"$k^\star={kp[i]:.2f}$", (kp[i], sp_[i]), xytext=(8, 8), textcoords="offset points")
        ax.set_ylim(-0.1, 0.05)
        ax.set_ylabel(r"$\mathrm{Im}\,\omega(k)$")
        ax.set_title(rf"{title}:  $\bar n={n0}$, $u_d={u}$  "
                     rf"($c_2={m.c2(n0, u):+.3f}$, $Q={m.Q(n0, u):+.2f}$)", fontsize=11)
        ax.grid(alpha=0.25)
    axs[-1].set_xlabel(r"$k$")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{OUT}/fig1_growth_rates.{ext}", dpi=200)
    plt.close()


def phase_curves(n_lo=0.5, n_hi=6.0, N=221):
    ns = np.linspace(n_lo, n_hi, N)
    uc = np.array([m.u_c(x) for x in ns])
    v2 = m.v2(ns)
    kc = np.array([m.sigma_max(x, u * (1 + 1e-6), kmax=40, nk=20000)[1] for x, u in zip(ns, uc)])
    return ns, uc, v2, kc


def fig_phase_diagram_analytic(curves, n_star):
    ns, uc, v2, kc = curves
    u_top = 5.5
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.fill_between(ns, 1.5, uc, color=C_ST, alpha=0.18, lw=0, label="stable")
    ax.fill_between(ns, uc, np.minimum(v2, u_top), where=ns <= n_star, color=C_I, alpha=0.30, lw=0,
                    label=r"type I: $u_c<u_d<v_2$ (long waves stable)")
    ax.fill_between(ns, np.minimum(v2, u_top), u_top, color=C_II, alpha=0.30, lw=0,
                    label=r"type II: $u_d>v_2$ (long waves unstable)")
    ax.plot(ns, uc, color="k", lw=1.8, label=r"$u_c(\bar n)$ (onset, full dispersion)")
    ax.plot(ns, v2, color="k", lw=1.4, ls="--", label=r"$v_2(\bar n)$: $c_2=0$")
    ax.axvline(n_star, color="0.25", lw=1, ls=":")
    ax.text(n_star + 0.06, 1.62, rf"$n^\star={n_star:.3f}$", fontsize=11)
    for (n0, u, c) in [(3.0, 3.10, C_I), (3.43, 3.03, C_II)]:
        ax.plot(n0, u, "*", color=c, ms=13, mec="k", mew=0.7)
    ax.set_xlim(ns[0], ns[-1]); ax.set_ylim(1.5, u_top)
    ax.set_xlabel(r"density $\bar n$"); ax.set_ylabel(r"drift velocity $u_d$")
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{OUT}/phase_diagram_linear.{ext}", dpi=200)
    plt.close()


def fig_qtilde_and_dn_dp(n_star):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ns = np.linspace(0.5, 6, 400)
    q = np.array([m.Qtilde(x) for x in ns])
    ax = axs[0]
    ax.axhline(0, color="0.6", lw=0.8)
    ax.plot(ns, q, color="k", lw=1.8)
    ax.fill_between(ns, q, 0, where=q > 0, color=C_I, alpha=0.3, lw=0, label=r"$\tilde Q>0$: type I")
    ax.fill_between(ns, q, 0, where=q < 0, color=C_II, alpha=0.3, lw=0, label=r"$\tilde Q<0$: type II")
    ax.axvline(n_star, color="0.25", ls=":", lw=1)
    ax.set_ylim(-3, 3); ax.set_xlabel(r"$\bar n$"); ax.set_ylabel(r"$\tilde Q(\bar n)=Q(\bar n, v_2)$")
    ax.set_title(rf"$D_n={m.Dn}$, $D_p={m.Dp}$: single root $n^\star={n_star:.3f}$", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
    ax = axs[1]
    r = np.linspace(0.0, 0.999, 120)
    nst = []
    for x in r:
        roots = Model(Dn=0.5, Dp=0.5 * x).n_star(lo=0.01, hi=60)
        nst.append(roots[0] if roots else np.nan)
    ax.plot(r, nst, color="k", lw=1.8, label=r"$D_n=0.5$")
    r2 = np.linspace(0.0, 0.999, 60)
    nst2 = []
    for x in r2:
        roots = Model(Dn=0.1, Dp=0.1 * x).n_star(lo=0.01, hi=60)
        nst2.append(roots[0] if roots else np.nan)
    ax.plot(r2, nst2, color="k", lw=1.4, ls="--", label=r"$D_n=0.1$")
    ax.plot(0.2, n_star, "o", color="k", ms=6, label="parameters of the notes")
    ax.axvspan(1.0, 1.3, color=C_II, alpha=0.3, lw=0)
    ax.text(1.02, 2.4, r"$\tilde Q<0$" + "\nfor all " + r"$\bar n$" + "\n(no " + r"$n^\star$)", fontsize=10)
    ax.set_xlim(0, 1.3); ax.set_ylim(0, 6)
    ax.set_xlabel(r"$D_p/D_n$"); ax.set_ylabel(r"$n^\star$")
    ax.set_title(r"$n^\star$ exists only for $D_n>D_p$ ($D_n=D_p$: no type I at all)", fontsize=11)
    ax.legend(fontsize=9, loc="upper right"); ax.grid(alpha=0.25)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(f"{OUT}/qtilde_nstar.{ext}", dpi=200)
    plt.close()


if __name__ == "__main__":
    symbolic_series()
    n_star = m.n_star()
    print("n* roots:", n_star)
    n_star = n_star[0]
    for (n0, u) in [(3.0, 3.10), (3.43, 3.03)]:
        s, k = m.sigma_max(n0, u)
        print(f"n={n0}, u={u}: type {m.mi_type(n0, u)}, sigma*={s:.4f}, k*={k:.3f}, u_c={m.u_c(n0):.4f}, v2={m.v2(n0):.4f}")
    fig_growth_rates()
    curves = phase_curves()
    np.savez(f"{OUT}/phase_curves.npz", n=curves[0], u_c=curves[1], v2=curves[2], k_c=curves[3], n_star=n_star)
    i = curves[0] > n_star
    print("max |u_c - v2| for n > n*:", np.max(np.abs(curves[1][i] - curves[2][i])))
    print("min (v2 - u_c) for n < n*-0.05:", np.min((curves[2] - curves[1])[curves[0] < n_star - 0.05]))
    fig_phase_diagram_analytic(curves, n_star)
    fig_qtilde_and_dn_dp(n_star)
    for D in [(0.5, 0.5), (0.1, 0.1), (0.0, 0.1)]:
        mm = Model(Dn=D[0], Dp=D[1])
        ns = np.linspace(0.05, 20, 300)
        print(f"Dn={D[0]}, Dp={D[1]}: max Q~ = {max(mm.Qtilde(x) for x in ns):+.3e}, "
              f"type-I points just above u_c: {sum(mm.mi_type(x, mm.u_c(x) + 1e-3) == 1 for x in ns[::10])}")
