import numpy as np
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga

benchmarks = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5, 10),
}

for name, (f, lo, hi) in benchmarks.items():
    finals = [run_ga(f, 10, lo, hi, seed=s)[2][-1] for s in range(5)]
    print(name, "| finals:", np.round(finals, 4))
    print("   mean:", np.mean(finals), "| std:", np.std(finals))