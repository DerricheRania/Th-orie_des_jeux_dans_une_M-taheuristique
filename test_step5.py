import numpy as np
from operators import elitist_replacement

pop = np.array([[1.0], [2.0], [3.0], [4.0]])
fit = np.array([7.88, 16.75, 39.09, 15.00])
off = np.array([[5.0], [6.0], [7.0], [8.0]])
off_fit = np.array([9.0, 12.0, 5.0, 20.0])

new_pop, new_fit = elitist_replacement(pop, fit, off, off_fit, n_elite=1)
print(new_pop.ravel())   # attendu: [1. 7. 5. 6.]
print(new_fit)           # attendu: [ 7.88  5.    9.   12.  ]