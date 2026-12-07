import numpy as np
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga
from hybrid_ga import run_hybrid_ga

tests = [("Sphere", sphere, -5.12, 5.12),
         ("Rastrigin", rastrigin, -5.12, 5.12),
         ("Rosenbrock", rosenbrock, -5, 10)]
D, seeds = 10, range(20)

variants = {
    "GA classique":      lambda f, lo, hi, s: run_ga(f, D, lo, hi, seed=s, beta=2.0)[2][-1],
    "Hybride eta=0":     lambda f, lo, hi, s: run_hybrid_ga(f, D, lo, hi, seed=s, eta=0.0)[2][-1],
    "Ancien q=0.5 x=0.2": lambda f, lo, hi, s: run_hybrid_ga(f, D, lo, hi, seed=s, q=0.5, x_min=0.2)[2][-1],
    "Best x_min=0.1":    lambda f, lo, hi, s: run_hybrid_ga(f, D, lo, hi, seed=s, mode="best", x_min=0.1)[2][-1],
    "Best x_min=0.2":    lambda f, lo, hi, s: run_hybrid_ga(f, D, lo, hi, seed=s, mode="best", x_min=0.2)[2][-1],
}

for name, f, lo, hi in tests:
    print(f"\n{name}")
    for vname, run in variants.items():
        v = [run(f, lo, hi, s) for s in seeds]
        print(f"  {vname:20s} moyenne = {np.mean(v):9.4f}   médiane = {np.median(v):9.4f}   écart-type = {np.std(v):9.4f}")