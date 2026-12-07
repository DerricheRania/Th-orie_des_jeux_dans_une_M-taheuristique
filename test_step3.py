import numpy as np
from operators import arithmetic_crossover

rng = np.random.default_rng(0)
p1 = np.array([[1.0, 2.0]])
p2 = np.array([[3.0, -2.0]])

c1, c2 = arithmetic_crossover(p1, p2, pc=1.0, rng=rng)
print(c1, c2)
print("somme enfants:", c1 + c2, "| somme parents:", p1 + p2)