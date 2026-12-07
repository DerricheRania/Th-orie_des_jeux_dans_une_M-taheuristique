import numpy as np
import matplotlib.pyplot as plt
from problems import sphere, rastrigin, rosenbrock
from hybrid_ga import run_hybrid_ga

tests = [("Sphere", sphere, -5.12, 5.12),
         ("Rastrigin", rastrigin, -5.12, 5.12),
         ("Rosenbrock", rosenbrock, -5, 10)]
D, seeds = 10, range(100, 130)
noms = ["Exploration", "Balanced", "Exploitation"]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, f, lo, hi) in zip(axes, tests):
    allsh = []
    for s in seeds:
        sh = np.array(run_hybrid_ga(f, D, lo, hi, seed=s, mode="best", x_min=0.2)[5])
        allsh.append(np.vstack([sh, np.repeat(sh[-1:], 200 - len(sh), axis=0)]) if len(sh) < 200 else sh[:200])
    m = np.mean(allsh, axis=0)
    for k, n in enumerate(noms):
        ax.plot(m[:, k], label=n)
    ax.set_title(name)
    ax.set_xlabel("génération")
    ax.set_ylabel("part moyenne")
    ax.legend()
plt.tight_layout()
plt.savefig("partage.png", dpi=150)
plt.show()