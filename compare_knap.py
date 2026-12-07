import time
import numpy as np
from scipy.stats import wilcoxon
from knapsack import make_instance, dp_optimum, make_fitness
from ga_bin import run_ga_bin, run_hybrid_bin

seeds = range(100, 130)

for n in (100, 200):
    w, v, cap = make_instance(n=n, seed=0)
    opt = dp_optimum(w, v, cap)
    f = make_fitness(w, v, cap)
    total = int(v.sum())
    target = total - opt                      # f de l'optimum

    algos = {
        "GA classique":     lambda s: run_ga_bin(f, n, seed=s, target=target),
        "Hybride sans jeu": lambda s: run_hybrid_bin(f, n, seed=s, target=target, eta=0.0),
        "Hybride avec jeu": lambda s: run_hybrid_bin(f, n, seed=s, target=target),
    }

    res, times = {}, {}
    for name, run in algos.items():
        t0, gaps = time.time(), []
        for s in seeds:
            best_f = run(s)[2][-1]
            gaps.append(100.0 * (best_f - target) / opt)   # écart à l'optimum en %
        res[name] = np.array(gaps)
        times[name] = time.time() - t0

    print(f"\nSac à dos n={n} (optimum = {opt}, succès si écart < 1 %)")
    for a, g in res.items():
        print(f"  {a:18s} meilleur={g.min():6.3f}%  moyenne={g.mean():6.3f}%  "
              f"écart-type={g.std():6.3f}  succès={np.mean(g < 1.0)*100:5.1f}%  "
              f"temps={times[a]:6.1f}s")
    for other in ["GA classique", "Hybride sans jeu"]:
        try:
            p = wilcoxon(res["Hybride avec jeu"], res[other]).pvalue
        except ValueError:
            p = float("nan")
        print(f"  Wilcoxon  jeu vs {other:17s}: p = {p:.4f}")