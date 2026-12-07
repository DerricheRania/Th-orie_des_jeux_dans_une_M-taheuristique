from dataclasses import dataclass
import numpy as np
from binary_ops import tournament_selection, uniform_crossover, bitflip_mutation

@dataclass
class BinAgent:
    name: str
    pm: float

def make_bin_agents(n):
    return [BinAgent("Exploration", 3.0 / n),
            BinAgent("Balanced", 1.0 / n),
            BinAgent("Exploitation", 0.3 / n)]

def generate_offspring_bin(agent, pop, fit, n_pairs, pc, rng):
    i1 = tournament_selection(fit, n_pairs, rng)
    i2 = tournament_selection(fit, n_pairs, rng)
    c1, c2 = uniform_crossover(pop[i1], pop[i2], pc, rng)
    off = np.vstack((c1, c2))
    return bitflip_mutation(off, agent.pm, rng)