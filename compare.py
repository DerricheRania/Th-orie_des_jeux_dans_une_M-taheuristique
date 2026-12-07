import numpy as np
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga                      # adapte: nom du fichier du GA classique
from hybrid_ga import run_hybrid_ga        # adapte: nom du fichier de l'hybride

tests = [("Sphere", sphere, -5.12, 5.12),
         ("Rastrigin", rastrigin, -5.12, 5.12),
         ("Rosenbrock", rosenbrock, -5, 10)]
D, seeds = 10, range(10)

for name, f, lo, hi in tests:
    res = {"GA classique": [], "Hybride eta=0": [], "Hybride eta=0.5": []}
    for s in seeds:
        res["GA classique"].append(run_ga(f, D, lo, hi, seed=s, beta=2.0)[2][-1])
        res["Hybride eta=0"].append(run_hybrid_ga(f, D, lo, hi, seed=s, eta=0.0)[2][-1])
        res["Hybride eta=0.5"].append(run_hybrid_ga(f, D, lo, hi, seed=s, eta=0.5)[2][-1])
    print(f"\n{name}")
    for k, v in res.items():
        print(f"  {k:16s} moyenne = {np.mean(v):10.4f}   écart-type = {np.std(v):9.4f}")