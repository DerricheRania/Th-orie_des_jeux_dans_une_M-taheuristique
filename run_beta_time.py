import numpy as np
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga

N = 50
benchmarks = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5, 10),
}
for bname, (f, lo, hi) in benchmarks.items():
    for beta in (0.5, 1, 2, 5):
        hists = [run_ga(f, 10, lo, hi, beta=beta, seed=s)[2] for s in range(5)]
        row = []
        for ev in (1000, 3000, 10000):
            g = min(ev // N - 1, len(hists[0]) - 1)
            row.append(np.median([h[g] for h in hists]))
        print(f"{bname:11s} beta={beta:<4}", np.round(row, 4))