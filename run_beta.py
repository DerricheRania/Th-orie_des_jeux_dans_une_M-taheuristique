import numpy as np
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga

benchmarks = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5, 10),
}

for bname, (f, lo, hi) in benchmarks.items():
    for beta in (0.5, 1, 2, 5):
        finals = [run_ga(f, 10, lo, hi, beta=beta, seed=s)[2][-1] for s in range(5)]
        print(f"{bname:11s} beta={beta:<4} médiane={np.median(finals):.4g}  "
              f"moyenne={np.mean(finals):.4g}")