import numpy as np
import matplotlib.pyplot as plt
from knapsack import make_instance, dp_optimum, make_fitness
from ga_bin import run_ga_bin, run_hybrid_bin

seeds, N = range(100, 130), 50
noms = ["Exploration", "Balanced", "Exploitation"]

def pad(a, L):
    a = np.asarray(a)
    if len(a) >= L:
        return a[:L]
    return np.concatenate([a, np.repeat(a[-1:], L - len(a), axis=0)])

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for col, n in enumerate((200, 1000)):
    w, v, cap = make_instance(n=n, seed=0)
    opt = dp_optimum(w, v, cap)
    f = make_fitness(w, v, cap)
    target = int(v.sum()) - opt

    runs = {
        "GA classique":     lambda s: run_ga_bin(f, n, seed=s, target=target),
        "Hybride sans jeu": lambda s: run_hybrid_bin(f, n, seed=s, target=target, eta=0.0),
        "Hybride avec jeu": lambda s: run_hybrid_bin(f, n, seed=s, target=target),
    }
    L = 10000 // N
    shares_all = []
    for name, run in runs.items():
        gaps = []
        for s in seeds:
            out = run(s)
            gaps.append(pad(100.0 * (np.array(out[2]) - target) / opt, L))
            if name == "Hybride avec jeu":
                shares_all.append(pad(np.array(out[5]), L))
        axes[0, col].plot((np.arange(L) + 1) * N, np.mean(gaps, axis=0), label=name)
    axes[0, col].set_yscale("log")
    axes[0, col].set_title(f"Sac à dos n={n} : écart à l'optimum (%)")
    axes[0, col].set_xlabel("évaluations")
    axes[0, col].legend()

    m = np.mean(shares_all, axis=0)
    for k, nom in enumerate(noms):
        axes[1, col].plot(m[:, k], label=nom)
    axes[1, col].set_title(f"n={n} : parts des agents (hybride avec jeu)")
    axes[1, col].set_xlabel("génération")
    axes[1, col].legend()

plt.tight_layout()
plt.savefig("courbes_knap.png", dpi=150)
plt.show()