import time
import numpy as np
from scipy.stats import wilcoxon
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga
from hybrid_ga import run_hybrid_ga

tests = [("Sphere", sphere, -5.12, 5.12, 1e-2),
         ("Rastrigin", rastrigin, -5.12, 5.12, 1.0),
         ("Rosenbrock", rosenbrock, -5, 10, 10.0)]
D, seeds = 10, range(100, 130)

algos = {
    "GA classique": lambda f, lo, hi, s: run_ga(f, D, lo, hi, seed=s, beta=2.0),
    "Hybride sans jeu": lambda f, lo, hi, s: run_hybrid_ga(f, D, lo, hi, seed=s, eta=0.0),
    "Hybride avec jeu": lambda f, lo, hi, s: run_hybrid_ga(f, D, lo, hi, seed=s, mode="best", x_min=0.2),
}

for name, f, lo, hi, thr in tests:
    res, times = {}, {}
    for aname, run in algos.items():
        vals, t0 = [], time.time()
        for s in seeds:
            vals.append(run(f, lo, hi, s)[2][-1])
        res[aname] = np.array(vals)
        times[aname] = time.time() - t0
    print(f"\n{name} (seuil de succès : f < {thr})")
    for a, v in res.items():
        print(f"  {a:18s} meilleur={v.min():9.4f} moyenne={v.mean():9.4f} "
              f"écart-type={v.std():9.4f} succès={np.mean(v < thr)*100:5.1f}% "
              f"temps={times[a]:6.1f}s")
    for other in ["GA classique", "Hybride sans jeu"]:
        try:
            p = wilcoxon(res["Hybride avec jeu"], res[other]).pvalue
        except ValueError:
            p = float("nan")
        print(f"  Wilcoxon  jeu vs {other:17s}: p = {p:.4f}")