import numpy as np
import matplotlib.pyplot as plt
from problems import sphere, rastrigin, rosenbrock
from ga import run_ga

benchmarks = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5, 10),
}
pop_size, dim = 50, 10

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, (f, lo, hi)) in zip(axes, benchmarks.items()):
    _, fit, hist, evals = run_ga(f, dim, lo, hi, pop_size=pop_size, seed=0)
    x = pop_size * (np.arange(len(hist)) + 1)
    ax.semilogy(x, hist)
    ax.set_title(name)
    ax.set_xlabel("évaluations")
    ax.set_ylabel("meilleur f")
    print(name, "| final :", hist[-1], "| évals :", evals)

plt.tight_layout()
plt.savefig("convergence.png")
plt.show()