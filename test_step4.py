import numpy as np
from operators import gaussian_mutation

rng = np.random.default_rng(0)
pop = np.zeros((1000, 5))
out = gaussian_mutation(pop, pm=0.2, sigma=0.5, lower=-5, upper=5, rng=rng)

changed = out != 0
print("fraction mutée:", changed.mean())            # attendu ~0.2
print("écart-type du bruit:", out[changed].std())   # attendu ~0.5
print("min/max:", out.min(), out.max())             # dans [-5, 5]