import numpy as np
from problems import init_population, evaluate
from operators import (roulette_selection, arithmetic_crossover,
                       gaussian_mutation, elitist_replacement)

def run_ga(func, dim, lower, upper, pop_size=50, max_evals=10000,
           pc=0.9, pm=None, sigma=None, n_elite=1, seed=0, tol=1e-8,beta=1.0):
    rng = np.random.default_rng(seed)
    pm = 1.0 / dim if pm is None else pm
    sigma = 0.1 * (upper - lower) if sigma is None else sigma

    pop = init_population(pop_size, dim, lower, upper, rng)
    fit = evaluate(pop, func)
    evals = pop_size
    history = [fit.min()]                 # best f at each generation

    while evals + pop_size <= max_evals and fit.min() > tol:
        n_pairs = pop_size // 2
        i1 = roulette_selection(fit, n_pairs, rng,beta)
        i2 = roulette_selection(fit, n_pairs, rng,beta)
        c1, c2 = arithmetic_crossover(pop[i1], pop[i2], pc, rng)
        off = np.vstack((c1, c2))
        off = gaussian_mutation(off, pm, sigma, lower, upper, rng)
        off_fit = evaluate(off, func)
        evals += pop_size
        pop, fit = elitist_replacement(pop, fit, off, off_fit, n_elite)
        history.append(fit.min())

    return pop, fit, history, evals