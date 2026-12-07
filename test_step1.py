import numpy as np
from problems import sphere, init_population, evaluate

rng = np.random.default_rng(42)
pop = init_population(pop_size=4, dim=2, lower=-5, upper=5, rng=rng)
fit = evaluate(pop, sphere)

print(pop)
print(fit)
print("Best index individu:", np.argmin(fit), "| best value:", fit.min())