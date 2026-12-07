import numpy as np
from problems import init_population, evaluate
from operators import elitist_replacement
from agents import (make_agents, allocate_pairs, generate_offspring,
                    payoffs, update_shares,payoffs_best)

def run_hybrid_ga(func, dim, lower, upper, pop_size=50, max_evals=10000,
                  pc=0.9, n_elite=1, shares=None, seed=0, tol=1e-8,
                  eta=0.5, x_min=0.1, q=0.5,mode="top", lam=0.2):
    rng = np.random.default_rng(seed)
    agents = make_agents(dim, lower, upper)
    shares = np.full(len(agents), 1 / len(agents)) if shares is None else np.asarray(shares)

    pop = init_population(pop_size, dim, lower, upper, rng)
    fit = evaluate(pop, func)
    evals = pop_size
    history = [fit.min()]
    share_hist = [shares.copy()]
    log = []
    pi_s = np.zeros(len(agents))
    while evals + pop_size <= max_evals and fit.min() > tol:
        counts = allocate_pairs(shares, pop_size // 2)
        parts, origin = [], []
        for k, (agent, c) in enumerate(zip(agents, counts)):
            parts.append(generate_offspring(agent, pop, fit, c, pc, lower, upper, rng))
            origin.append(np.full(2 * c, k))
        off = np.vstack(parts)
        origin = np.concatenate(origin)

        off_fit = evaluate(off, func)
        evals += pop_size
        log.append((origin, off_fit))

        if mode == "best":
            pi = payoffs_best(origin, off_fit, len(agents), fit.min())
            pi_s = (1 - lam) * pi_s + lam * pi
            shares = update_shares(shares, pi_s, eta, x_min)
        else:
            pi = payoffs(origin, off_fit, len(agents), q)
            shares = update_shares(shares, pi, eta, x_min)
        share_hist.append(shares.copy())

        pop, fit = elitist_replacement(pop, fit, off, off_fit, n_elite)
        history.append(fit.min())

    return pop, fit, history, evals, log, share_hist