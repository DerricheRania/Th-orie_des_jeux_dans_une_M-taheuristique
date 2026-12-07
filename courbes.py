import numpy as np
import matplotlib.pyplot as plt
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga
from hybrid_ga import run_hybrid_ga

tests = [("Sphere", sphere, -5.12, 5.12),
         ("Rastrigin", rastrigin, -5.12, 5.12),
         ("Rosenbrock", rosenbrock, -5, 10)]
D, seeds, N = 10, range(100, 130), 50

algos = {
    "GA classique": lambda f, lo, hi, s: run_ga(f, D, lo, hi, seed=s, beta=2.0)[2],
    "Hybride sans jeu": lambda f, lo, hi, s: run_hybrid_ga(f, D, lo, hi, seed=s, eta=0.0)[2],
    "Hybride avec jeu": lambda f, lo, hi, s: run_hybrid_ga(f, D, lo, hi, seed=s, mode="best", x_min=0.2)[2],
}

def pad(h, L):                      # si un run s'arrête tôt, on garde sa dernière valeur
    return np.array(h + [h[-1]] * (L - len(h)))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, f, lo, hi) in zip(axes, tests):
    for aname, run in algos.items():
        hs = [run(f, lo, hi, s) for s in seeds]
        L = max(len(h) for h in hs)
        mean = np.mean([pad(h, L) for h in hs], axis=0)
        ax.semilogy(np.arange(L) * N, mean, label=aname)
    ax.set_title(name)
    ax.set_xlabel("évaluations")
    ax.set_ylabel("meilleur f (moyenne sur 30 runs)")
    ax.legend()
plt.tight_layout()
plt.savefig("convergence.png", dpi=150)
plt.show()