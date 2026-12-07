from problems import sphere
from ga import run_ga

pop, fit, history, evals = run_ga(sphere, dim=10, lower=-5, upper=5, seed=0)

print("évaluations :", evals)
print("générations :", len(history) - 1)
print("meilleur f au début :", history[0])
print("meilleur f à la fin :", history[-1])
print("monotone ?", all(history[i+1] <= history[i] for i in range(len(history)-1)))