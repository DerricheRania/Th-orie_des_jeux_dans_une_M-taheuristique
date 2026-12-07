import numpy as np
from knapsack import make_instance, dp_optimum, make_fitness

w, v, cap = make_instance()
opt = dp_optimum(w, v, cap)
f = make_fitness(w, v, cap)
x = np.random.default_rng(0).integers(0, 2, size=100)
print("Optimum exact :", opt)
print("Valeur d'un individu aléatoire réparé :", int(v.sum()) - f(x))