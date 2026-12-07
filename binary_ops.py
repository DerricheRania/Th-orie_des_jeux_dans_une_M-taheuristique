import numpy as np

def init_binary(pop_size, n, rng):
    return rng.integers(0, 2, size=(pop_size, n))

def tournament_selection(fit, n_parents, rng, k=2):
    cand = rng.integers(0, len(fit), size=(n_parents, k))
    return cand[np.arange(n_parents), np.argmin(fit[cand], axis=1)]

def uniform_crossover(p1, p2, pc, rng):
    mask = rng.random(p1.shape) < 0.5
    c1 = np.where(mask, p1, p2)
    c2 = np.where(mask, p2, p1)
    copy = rng.random(p1.shape[0]) >= pc      # couples non croisés
    c1[copy] = p1[copy]
    c2[copy] = p2[copy]
    return c1, c2

def bitflip_mutation(pop, pm, rng):
    flip = rng.random(pop.shape) < pm
    return np.where(flip, 1 - pop, pop)