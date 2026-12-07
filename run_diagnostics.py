import numpy as np
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga

dim, N = 10, 50
benchmarks = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5, 10),
}

# A. phase comparison of the 3 agents
agents = {"Exploration": (0.5, 2 / dim, 0.2),
          "Balanced": (1.0, 1 / dim, 0.1),
          "Exploitation": (2.0, 1 / dim, 0.01)}
print("A. median best f at 1000 / 3000 / 10000 evaluations")
for bname, (f, lo, hi) in benchmarks.items():
    for aname, (beta, pm, frac) in agents.items():
        hists = [run_ga(f, dim, lo, hi, pm=pm, sigma=frac * (hi - lo),
                        beta=beta, seed=s)[2] for s in range(5)]
        row = []
        for ev in (1000, 3000, 10000):
            g = min(ev // N - 1, len(hists[0]) - 1)
            row.append(np.median([h[min(g, len(h) - 1)] for h in hists]))
        print(f"{bname:11s} {aname:12s}", np.round(row, 4))

# B. sigma alone (beta=1, pm=1/D)
print("\nB. median final f for different sigma (fraction of range)")
for bname, (f, lo, hi) in benchmarks.items():
    for frac in (0.01, 0.03, 0.1, 0.3):
        finals = [run_ga(f, dim, lo, hi, sigma=frac * (hi - lo),
                         seed=s)[2][-1] for s in range(5)]
        print(f"{bname:11s} sigma={frac:<5} {np.median(finals):.4g}")