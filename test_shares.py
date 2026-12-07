import numpy as np
import matplotlib.pyplot as plt
from problems import rastrigin
from hybrid_ga import run_hybrid_ga   # remplace hybrid_ga par le nom réel de ton fichier

pop, fit, history, evals, log, sh = run_hybrid_ga(rastrigin, 10, -5.12, 5.12, seed=0)
sh = np.array(sh)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, name in enumerate(["Exploration", "Balanced", "Exploitation"]):
    ax[0].plot(sh[:, k], label=name)
ax[0].set_title("Parts des agents")
ax[0].legend()
ax[1].semilogy(history)
ax[1].set_title("Meilleur f")
plt.tight_layout()
plt.show()