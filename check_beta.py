from problems import rastrigin
from ga import run_ga

a = run_ga(rastrigin, 10, -5.12, 5.12, beta=1.0, seed=0)[2][-1]
b = run_ga(rastrigin, 10, -5.12, 5.12, beta=5.0, seed=0)[2][-1]
print(a, b)