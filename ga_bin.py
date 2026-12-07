import numpy as np
from problems import evaluate
from operators import elitist_replacement
from binary_ops import (init_binary, tournament_selection,
                        uniform_crossover, bitflip_mutation)
from agents import allocate_pairs, payoffs_best, update_shares
from agents_bin import make_bin_agents, generate_offspring_bin

def run_ga_bin(func, n, pop_size=50, max_evals=10000, pc=0.9, pm=None,
               n_elite=1, seed=0, target=-np.inf):
    rng = np.random.default_rng(seed)
    pm = 1.0 / n if pm is None else pm

    pop = init_binary(pop_size, n, rng)
    fit = evaluate(pop, func)
    evals = pop_size
    history = [fit.min()]

    while evals + pop_size <= max_evals and fit.min() > target:
        n_pairs = pop_size // 2
        i1 = tournament_selection(fit, n_pairs, rng)
        i2 = tournament_selection(fit, n_pairs, rng)
        c1, c2 = uniform_crossover(pop[i1], pop[i2], pc, rng)
        off = bitflip_mutation(np.vstack((c1, c2)), pm, rng)
        off_fit = evaluate(off, func)
        evals += pop_size
        pop, fit = elitist_replacement(pop, fit, off, off_fit, n_elite)
        history.append(fit.min())

    return pop, fit, history, evals


def run_hybrid_bin(func, n, pop_size=50, max_evals=10000, pc=0.9, n_elite=1,
                   shares=None, seed=0, target=-np.inf,
                   eta=0.5, x_min=0.2, lam=0.2):
    rng = np.random.default_rng(seed)
    agents = make_bin_agents(n)
    shares = np.full(len(agents), 1 / len(agents)) if shares is None else np.asarray(shares)

    pop = init_binary(pop_size, n, rng)
    fit = evaluate(pop, func)
    evals = pop_size
    history = [fit.min()]
    share_hist = [shares.copy()]
    pi_s = np.zeros(len(agents))

    while evals + pop_size <= max_evals and fit.min() > target:
        counts = allocate_pairs(shares, pop_size // 2)
        parts, origin = [], []
        for k, (agent, c) in enumerate(zip(agents, counts)):
            parts.append(generate_offspring_bin(agent, pop, fit, c, pc, rng))
            origin.append(np.full(2 * c, k))
        off = np.vstack(parts)
        origin = np.concatenate(origin)

        off_fit = evaluate(off, func)
        evals += pop_size

        pi = payoffs_best(origin, off_fit, len(agents), fit.min())
        pi_s = (1 - lam) * pi_s + lam * pi
        shares = update_shares(shares, pi_s, eta, x_min)
        share_hist.append(shares.copy())

        pop, fit = elitist_replacement(pop, fit, off, off_fit, n_elite)
        history.append(fit.min())

    return pop, fit, history, evals, [], share_hist