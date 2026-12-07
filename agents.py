from dataclasses import dataclass
import numpy as np
from operators import roulette_selection, arithmetic_crossover, gaussian_mutation

@dataclass
class Agent:
    name: str
    beta: float
    pm: float
    sigma: float          # valeur absolue

def make_agents(dim, lower, upper):
    r = upper - lower
    beta, pm = 2.0, 1 / dim
    return [Agent("Exploration",  beta, pm, 0.3 * r),
            Agent("Balanced",     beta, pm, 0.1 * r),
            Agent("Exploitation", beta, pm, 0.03 * r)]

def allocate_pairs(shares, total_pairs):
    """Convertit des parts (somme 1) en nombres entiers de couples (somme = total_pairs).8,33 → 9, 8, 8 """ 
    raw = np.asarray(shares) * total_pairs
    counts = np.floor(raw).astype(int)
    remainder = total_pairs - counts.sum()
    order = np.argsort(raw - counts)[::-1]       # plus grandes parties décimales d'abord
    counts[order[:remainder]] += 1
    return counts

def generate_offspring(agent, pop, fit, n_pairs, pc, lower, upper, rng):
    i1 = roulette_selection(fit, n_pairs, rng, agent.beta)
    i2 = roulette_selection(fit, n_pairs, rng, agent.beta)
    c1, c2 = arithmetic_crossover(pop[i1], pop[i2], pc, rng)
    off = np.vstack((c1, c2))
    return gaussian_mutation(off, agent.pm, agent.sigma, lower, upper, rng)

def payoffs(origin, off_fit, n_agents, q=0.5):
    """q = fraction des meilleurs enfants considérés comme 'succès'."""
    k = max(1, int(len(off_fit) * q))
    top = np.argsort(off_fit)[:k]
    s = np.bincount(origin[top], minlength=n_agents)
    n = np.bincount(origin, minlength=n_agents)
    return s / np.maximum(n, 1)

def update_shares(shares, pi, eta=0.5, x_min=0.1):
    pbar = shares @ pi
    if pbar <= 0:
        return shares
    new = shares * (1 + eta * (pi - pbar) / pbar)
    new /= new.sum()
    new = np.maximum(new, x_min)
    return new / new.sum()

def payoffs_best(origin, off_fit, n_agents, best):
    """Proportion d'enfants de chaque agent meilleurs que le meilleur actuel."""
    wins = off_fit < best
    s = np.bincount(origin[wins], minlength=n_agents)
    n = np.bincount(origin, minlength=n_agents)
    return s / np.maximum(n, 1)

