import numpy as np
from knapsack import make_instance, dp_optimum, make_fitness
from ga_bin import run_ga_bin, run_hybrid_bin

n, seeds = 1000, range(0, 20)
w, v, cap = make_instance(n=n, seed=0)
opt = dp_optimum(w, v, cap)
f = make_fitness(w, v, cap)
target = int(v.sum()) - opt

base = dict(eta=0.5, x_min=0.2, lam=0.2)
grid = [("eta", [0.0, 0.25, 0.5, 1.0]),
        ("x_min", [0.05, 0.1, 0.2, 0.3]),
        ("lam", [0.05, 0.2, 0.5])]

configs = {"GA classique": lambda s: run_ga_bin(f, n, seed=s, target=target)}
seen = set()
for param, values in grid:
    for val in values:
        p = dict(base)
        p[param] = val
        key = tuple(sorted(p.items()))
        if key in seen:
            continue
        seen.add(key)
        label = f"eta={p['eta']:<4} x_min={p['x_min']:<4} lam={p['lam']:<4}"
        configs[label] = (lambda p: lambda s: run_hybrid_bin(f, n, seed=s, target=target, **p))(p)

print(f"Sac à dos n={n}, optimum={opt}, 20 seeds (0 à 19)")
for label, run in configs.items():
    gaps = np.array([100.0 * (run(s)[2][-1] - target) / opt for s in seeds])
    print(f"  {label:34s} moyenne={gaps.mean():6.3f}%  médiane={np.median(gaps):6.3f}%  écart-type={gaps.std():6.3f}")