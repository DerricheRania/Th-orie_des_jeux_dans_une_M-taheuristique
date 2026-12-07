import numpy as np

def sphere(x):
    return np.sum(x ** 2)

def init_population(pop_size, dim, lower, upper, rng):
    """Return a (pop_size, dim) matrix of uniform random individuals."""
    return rng.uniform(lower, upper, size=(pop_size, dim))

def evaluate(pop, func):
    """Return a vector with the objective value of each individual."""
    return np.array([func(ind) for ind in pop])

def rastrigin(x):
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))

def rosenbrock(x):
    return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)