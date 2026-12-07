import numpy as np

def roulette_selection(fit, n_parents, rng, beta=1.0):
    scores = (1.0 / (1.0 + fit)) ** beta
    probs = scores / scores.sum()
    return rng.choice(len(fit), size=n_parents, p=probs)

def arithmetic_crossover(p1, p2, pc, rng):
    """p1, p2: (n, dim) parents. Returns two (n, dim) offspring matrices."""
    n = p1.shape[0]
    alpha = rng.random((n, 1))
    c1 = alpha * p1 + (1 - alpha) * p2
    c2 = (1 - alpha) * p1 + alpha * p2
    copy = rng.random(n) >= pc          # couples that are NOT crossed
    c1[copy] = p1[copy]
    c2[copy] = p2[copy]
    return c1, c2

def gaussian_mutation(pop, pm, sigma, lower, upper, rng):
    mask = rng.random(pop.shape) < pm            # True = this gene mutates
    noise = rng.normal(0.0, sigma, size=pop.shape)
    mutated = pop + mask * noise                 # noise only where mask is True
    return np.clip(mutated, lower, upper)        # stay inside the bounds

def elitist_replacement(pop, fit, offspring, off_fit, n_elite):
    """Keep the n_elite best parents + the best (N - n_elite) offspring."""
    n = len(pop)
    elite_idx = np.argsort(fit)[:n_elite]               # best parents
    keep_idx = np.argsort(off_fit)[:n - n_elite]        # best offspring
    new_pop = np.vstack((pop[elite_idx], offspring[keep_idx]))
    new_fit = np.concatenate((fit[elite_idx], off_fit[keep_idx]))
    return new_pop, new_fit
