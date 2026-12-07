import numpy as np
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga
from hybrid_ga import run_hybrid_ga

benchmarks = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5, 10),
}
seeds = range(10)

for bname, (f, lo, hi) in benchmarks.items():
    base = [run_ga(f, 10, lo, hi, beta=2.0, seed=s)[2][-1] for s in seeds]
    print(f"{bname:11s} GA base (beta=2)        médiane={np.median(base):.4g}  moyenne={np.mean(base):.4g}")
    for name, shares in [("100% Exploration ", [1, 0, 0]),
                         ("100% Balanced    ", [0, 1, 0]),
                         ("100% Exploitation", [0, 0, 1]),
                         ("mélange 1/3 chacun", None)]:
        res = [run_hybrid_ga(f, 10, lo, hi, shares=shares, seed=s)[2][-1] for s in seeds]
        print(f"{'':11s} {name}  médiane={np.median(res):.4g}  moyenne={np.mean(res):.4g}")