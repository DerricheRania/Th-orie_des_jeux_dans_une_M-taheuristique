import numpy as np
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga

dim = 10
benchmarks = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5, 10),
}
agents = {   # (beta, pm, sigma en fraction de l'intervalle)
    "Exploration": (0.5, 2 / dim, 0.2),
    "Balanced":    (1.0, 1 / dim, 0.1),
    "Exploitation": (2.0, 1 / dim, 0.01),
}

for bname, (f, lo, hi) in benchmarks.items():
    for aname, (beta, pm, frac) in agents.items():
        finals = [run_ga(f, dim, lo, hi, pm=pm, sigma=frac * (hi - lo),
                         beta=beta, seed=s)[2][-1] for s in range(5)]
        print(f"{bname:11s} {aname:12s} médiane={np.median(finals):.4g}  "
              f"moyenne={np.mean(finals):.4g}")

        