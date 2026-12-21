"""
Agreement between the spectral classification of the late state and the linear type I / type II,
for every dataset (spec_summary.json files) split by box size and seed.

    python spec_agree.py name1=summary1.json name2=summary2.json ...   -> figures/spec_agreement.json + table on stdout

Spectral class: shock if alpha < ALPHA_CUT (harmonic envelope close to the k^-2 of a jump),
running waves otherwise.  Only runs that formed a pattern (amp > 1e-3 n0, no cavitation) count.
"""
import os, sys, json
import numpy as np

ALPHA_CUT = 5.0
RULE = "alpha"   # "alpha": shock iff alpha < 5;  "two": shock iff k_p/k* < 0.5 or (alpha < 5 and N_h >= 10)


def is_shock(r, rule=None):
    rule = rule or RULE
    if rule == "alpha":
        return r["alpha_late"] < ALPHA_CUT
    return r["k_p_late"] / r["k_star"] < 0.5 or (r["alpha_late"] < ALPHA_CUT and r["N_h_late"] >= 10)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def table(rows):
    P = [r for r in rows if r["status"] not in ("vacuum", "blowup") and (r.get("amp_rel") or 0) > 1e-3
         and r.get("alpha_late") is not None and r["mi_type"] in (1, 2)]
    tab = np.zeros((2, 2), int)
    near = 0
    for r in P:
        s = int(is_shock(r))
        tab[r["mi_type"] - 1, s] += 1
        if s != (r["mi_type"] == 2) and (abs(r["u_d"] - r["v2"]) < 0.15 or r["u_d"] - r["u_c"] < 0.06):
            near += 1
    n = int(tab.sum())
    return dict(n=n, I_wave=int(tab[0, 0]), I_shock=int(tab[0, 1]), II_wave=int(tab[1, 0]), II_shock=int(tab[1, 1]),
                agree=float(np.trace(tab) / n) if n else np.nan, miss=int(n - np.trace(tab)), miss_near_boundary=near)


if __name__ == "__main__":
    if sys.argv[1].startswith("--rule="):
        RULE = sys.argv.pop(1).split("=", 1)[1]
    res = []
    for a in sys.argv[1:]:
        name, path = a.split("=", 1)
        rows = [r for r in json.load(open(path)) if "Cut" not in r["study"]]
        for L in sorted({round(r["L"], 2) for r in rows}):
            for s in sorted({r["seed"] for r in rows if round(r["L"], 2) == L}):
                sub = [r for r in rows if round(r["L"], 2) == L and r["seed"] == s]
                t = table(sub)
                if t["n"] < 20:
                    continue
                eps = sub[0].get("eps")
                res.append(dict(dataset=name, L=L, seed=s, eps=eps, **t))
    res.append(dict(dataset="all", L=None, seed=None, eps=None,
                    **{k: sum(r[k] for r in res) for k in ("n", "I_wave", "I_shock", "II_wave", "II_shock", "miss", "miss_near_boundary")}))
    res[-1]["agree"] = 1 - res[-1]["miss"] / res[-1]["n"]
    print(f"{'dataset':10s} {'L':>6s} {'seed':>4s} {'eps':>6s} {'runs':>5s}  I->wave I->shock II->wave II->shock  agree  misses(near boundary)")
    for r in res:
        print(f"{r['dataset']:10s} {r['L'] or '':>6} {'' if r['seed'] is None else r['seed']:>4} {r['eps'] or '':>6} {r['n']:5d}  "
              f"{r['I_wave']:7d} {r['I_shock']:8d} {r['II_wave']:8d} {r['II_shock']:9d}  {100 * r['agree']:5.1f}%  "
              f"{r['miss']} ({r['miss_near_boundary']})")
    json.dump(res, open(os.path.join(OUT, f"spec_agreement_{RULE}.json"), "w"), indent=1)
