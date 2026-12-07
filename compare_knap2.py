import numpy as np
from scipy.stats import wilcoxon
from knapsack import make_instance, dp_optimum, make_fitness
from ga_bin import run_ga_bin, run_hybrid_bin

seeds = range(100, 130)

for n in (200, 500, 1000):
    w, v, cap = make_instance(n=n, seed=0)
    opt = dp_optimum(w, v, cap)
    f = make_fitness(w, v, cap)
    target = int(v.sum()) - opt

    algos = {
        "GA classique":     lambda s: run_ga_bin(f, n, seed=s, target=target),
        "Hybride sans jeu": lambda s: run_hybrid_bin(f, n, seed=s, target=target, eta=0.0),
        "Hybride avec jeu": lambda s: run_hybrid_bin(f, n, seed=s, target=target),
    }

    res, evs = {}, {}
    for name, run in algos.items():
        gaps, ev = [], []
        for s in seeds:
            out = run(s)
            gaps.append(100.0 * (out[2][-1] - target) / opt)
            ev.append(out[3])
        res[name], evs[name] = np.array(gaps), np.array(ev)

    print(f"\nSac à dos n={n} (optimum = {opt}, succès si écart < 0,1 %)")
    for a, g in res.items():
        print(f"  {a:18s} moyenne={g.mean():6.3f}%  écart-type={g.std():6.3f}  "
              f"meilleur={g.min():6.3f}%  succès={np.mean(g < 0.1)*100:5.1f}%  "
              f"évaluations moy.={evs[a].mean():8.0f}")
    for other in ["GA classique", "Hybride sans jeu"]:
        try:
            p = wilcoxon(res["Hybride avec jeu"], res[other]).pvalue
        except ValueError:
            p = float("nan")
        print(f"  Wilcoxon  jeu vs {other:17s}: p = {p:.4f}")