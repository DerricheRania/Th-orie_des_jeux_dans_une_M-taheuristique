import numpy as np

def make_instance(n=100, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.integers(10, 101, size=n)
    v = w + 10                      # fortement corrélé : instance difficile
    cap = int(w.sum() // 2)
    return w, v, cap

def dp_optimum(w, v, cap):
    """Valeur optimale exacte (programmation dynamique)."""
    best = np.zeros(cap + 1, dtype=np.int64)
    for wi, vi in zip(w, v):
        best[wi:] = np.maximum(best[wi:], best[:cap + 1 - wi] + vi)
    return int(best[cap])

def make_fitness(w, v, cap):
    total = int(v.sum())
    order = np.argsort(v / w)       # objets les moins rentables d'abord
    def f(x):
        x = x.copy()
        load = w @ x
        if load > cap:
            for i in order:
                if x[i]:
                    x[i] = 0
                    load -= w[i]
                    if load <= cap:
                        break
        return total - int(v @ x)   # à minimiser
    return f