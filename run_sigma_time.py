import numpy as np
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga

N = 50
checkpoints = (1000, 3000, 10000)
benchmarks = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5, 10),
}

for bname, (f, lo, hi) in benchmarks.items():
    for frac in (0.01, 0.03, 0.1, 0.3):
        hists = [run_ga(f, 10, lo, hi, beta=2.0, sigma=frac * (hi - lo), seed=s)[2]
                 for s in range(10)]
        row = [np.median([h[min(ev // N - 1, len(h) - 1)] for h in hists])
               for ev in checkpoints]
        print(f"{bname:11s} sigma={frac:<5}", np.round(row, 4))
        