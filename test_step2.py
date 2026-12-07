import numpy as np
from operators import roulette_selection

rng = np.random.default_rng(0)
fit = np.array([7.88, 16.75, 39.09, 15.00])

winners = roulette_selection(fit, n_parents=100000, rng=rng,beta=2.0)
print(np.bincount(winners, minlength=4) / 100000)
# Attendu environ: [0.439, 0.220, 0.097, 0.244]